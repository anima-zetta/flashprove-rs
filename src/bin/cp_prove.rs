//! cp_prove: produce the GKR succinct proof of a model's inference on a request.
//!
//! Loads the spec, integer weights, and a trace (from `python/run_integer.py`),
//! reconstructs the token window from the prompt/output/fill files, derives the
//! lookup bounds, and writes a self-contained `GkrProofFile` (bincode) that
//! `cp_verify` checks without the trace.

#[path = "common/mod.rs"]
mod common;

use std::path::PathBuf;

use clap::Parser;
use flashprove::field::Fp;
use flashprove::gkr::driver::{
    ops_per_segment, DriverError, HeadSpec, LookupBounds, ProvedModel, SegmentBundle,
};
use flashprove::model::spec::{ModelSpec, Op};
use flashprove::pcs::whir_stacked::Params;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    spec: PathBuf,
    #[arg(long)]
    weights: PathBuf,
    #[arg(long)]
    trace: PathBuf,
    #[arg(long)]
    prompt: PathBuf, // x
    #[arg(long)]
    output: PathBuf, // y
    #[arg(long)]
    fill: PathBuf,
    #[arg(long)]
    out: PathBuf,
    /// Requant digit-decomposition width (bytes per value).
    #[arg(long, default_value_t = 6)]
    digits: usize,
    /// Softmax/reciprocal fixed-point exponent.
    #[arg(long, default_value_t = flashprove::model::spec::RECIP_Q)]
    rec_q: u32,
    /// `eps` for the RMSNorm denominator.
    #[arg(long, default_value_t = 1e-6)]
    eps: f64,
    /// Maximum number of committed tables per segment.
    #[arg(long, default_value_t = 40)]
    segments: usize,
    /// The cell holding the last logits row (the head's input).
    #[arg(long, default_value = "logits")]
    head_cell: String,
    /// Prove only this segment (debugging; the output file holds one segment).
    #[arg(long)]
    only: Option<usize>,
    /// Segments to prove at once. Segments share nothing, so they are independent; the
    /// cap is memory, not logic (see `MEM_BUDGET`).
    #[arg(long, default_value_t = 6)]
    prover_threads: usize,
}

fn main() {
    let args = Args::parse();

    let spec: ModelSpec = common::load(&args.spec);
    // Only the trace's headers are read here; each segment's cells are then read on
    // demand, so peak memory is one segment rather than the whole trace.
    let trace = flashprove::model::trace_file::TraceIndex::read(&args.trace).unwrap_or_else(|e| {
        panic!("trace {}: {e}", args.trace.display());
    });
    let x: Vec<usize> = common::load(&args.prompt);
    let y: Vec<usize> = common::load(&args.output);
    let fill: Vec<usize> = common::load(&args.fill);

    // Reconstruct the window the engine actually ran: x + y + fill, zero-padded to
    // the embedding row count (the window length).
    let l = trace.window_len().unwrap_or(x.len() + y.len() + fill.len());
    let mut window = Vec::with_capacity(l);
    window.extend_from_slice(&x);
    window.extend_from_slice(&y);
    window.extend_from_slice(&fill);
    window.resize(l, 0);

    let head_token = trace
        .head_token()
        .unwrap_or_else(|| panic!("trace has no head token"));

    // The final logits: one cell, or one per vocabulary shard (`spec.head`). The argmax is
    // over the shards concatenated in this order, so the global max is the largest of
    // their last-row maxima.
    let head_cells: Vec<String> = if spec.head.is_empty() {
        vec![args.head_cell.clone()]
    } else {
        spec.head.clone()
    };
    let head_cols: Vec<usize> = head_cells
        .iter()
        .map(|c| {
            let (_, cols) = trace
                .shape(c)
                .unwrap_or_else(|| panic!("trace has no head cell `{c}`"));
            cols
        })
        .collect();
    if head_token >= head_cols.iter().sum::<usize>() {
        panic!(
            "head token {head_token} is outside the {} logits columns",
            head_cols.iter().sum::<usize>()
        );
    }
    // A causal model's next-token prediction is read off the last *prompt* position, so
    // that is the row the head claim covers (`python/run_integer.py` records its argmax
    // as the trace's head token).
    let output_pos = x.len().saturating_sub(1);
    let head_max = head_cells
        .iter()
        .map(|c| {
            let logits = trace
                .cell(c)
                .unwrap_or_else(|e| panic!("trace cell {c}: {e}"));
            logits.values[output_pos * logits.cols..(output_pos + 1) * logits.cols]
                .iter()
                .copied()
                .max()
                .unwrap_or(i64::MIN)
        })
        .max()
        .unwrap_or(i64::MIN);
    // Which shard holds the token's column, and where in it.
    let head_specs = |segment: &[String]| -> Vec<HeadSpec> {
        let mut out = Vec::new();
        let mut offset = 0usize;
        for (c, cols) in head_cells.iter().zip(&head_cols) {
            let local = head_token.checked_sub(offset).filter(|t| *t < *cols);
            if segment.iter().any(|s| s == c) {
                out.push(HeadSpec {
                    logits: c.clone(),
                    row: output_pos,
                    token: local,
                    max: head_max,
                    cols: *cols,
                });
            }
            offset += cols;
        }
        out
    };
    // The bounds scan a handful of cells; they are read one at a time.
    let bounds = LookupBounds::derive_with(&spec, |name| trace.cell(name).ok());

    // Split the op graph into segments and tie every cross-segment input back to the
    // segment that owns it (see `driver::link_schedule`).
    let segment_cells = flashprove::gkr::driver::plan_segments_split(
        &spec.ops,
        &spec.cells,
        args.segments,
        &head_cells,
    );
    let per_segment =
        ops_per_segment(&spec.ops, &segment_cells).unwrap_or_else(|e| panic!("{e:?}"));
    let links = flashprove::gkr::driver::link_schedule(&segment_cells, &per_segment);
    let arity = |name: &str| {
        let (rows, cols) = trace
            .shape(name)
            .unwrap_or_else(|| panic!("trace has no `{name}` cell"));
        (rows * cols).next_power_of_two().trailing_zeros() as usize
    };
    let openings = flashprove::gkr::driver::link_openings(&links, segment_cells.len(), arity);

    // The segment that holds the token's own logits shard: the only one whose head claim
    // pins `head_token` to `head_max`.
    let head_segment = {
        let mut offset = 0usize;
        let mut owner = None;
        for (c, cols) in head_cells.iter().zip(&head_cols) {
            if head_token >= offset && head_token < offset + cols {
                owner = Some(c.clone());
            }
            offset += cols;
        }
        let owner = owner.expect("head token inside the logits columns");
        segment_cells
            .iter()
            .position(|cs| cs.iter().any(|c| c == &owner))
            .unwrap_or(segment_cells.len() - 1)
    };
    // Segments are proved independently: each opens its own transcript, its own
    // commitment and its own claims, and the only cross-segment ties are point openings
    // recorded inside both segments. So they can run concurrently, and the result is the
    // same proof, byte for byte. What limits concurrency is memory.
    //
    // Peak memory is dominated by the *tables a segment commits*, not by its trace cells
    // alone: a committed value is held as a field element, again as the rate-1/2 codeword
    // and once more in the Merkle tree its root needs. Measured, that is ~110 bytes per
    // value for a weight tensor whose prover is alive (a 2^26 tensor costs ~7.5 GB) and
    // ~32 bytes per value for the segment's own stacked witness. Two cliffs follow, and
    // both are visible in the spec:
    //
    //   * a vocabulary-sized tensor costs several GB on its own, and
    //   * every `requant` adds `digits` decompositions beside the cell it produces, so a
    //     segment's own table is several times the size of its trace cells.
    //
    // Weights are committed on first claim and released after their last, so the weight
    // side is the *largest* tensor a segment touches, not their sum.
    const WEIGHT_BYTES_PER_VALUE: usize = 112;
    const TABLE_BYTES_PER_VALUE: usize = 32;
    let weight_index = flashprove::model::weights::WeightIndex::read(&args.weights)
        .unwrap_or_else(|e| panic!("weights {}: {e}", args.weights.display()));
    let padded = |n: usize| n.next_power_of_two();
    let estimate: Vec<usize> = (0..segment_cells.len())
        .map(|s| {
            let cells: usize = segment_cells[s]
                .iter()
                .filter_map(|n| trace.shape(n))
                .map(|(r, c)| padded(r * c))
                .sum();
            let biggest_weight = per_segment[s]
                .iter()
                .filter_map(|op| match op {
                    Op::Matmul { weight, .. } | Op::Embed { weight, .. } => {
                        weight_index.shape(weight)
                    }
                    _ => None,
                })
                .map(|(r, c)| padded(r * c))
                .max()
                .unwrap_or(0);
            WEIGHT_BYTES_PER_VALUE * biggest_weight
                + TABLE_BYTES_PER_VALUE * cells * (args.digits + 1)
        })
        .collect();
    const MEM_BUDGET: usize = 7 << 30;
    // Alone when the estimate leaves no room for a second segment beside it. This is a
    // property of the spec — a vocabulary-sized tensor, a long-window requant — rather
    // than of a named op, so it holds as models grow; it replaces the `embed`/head-cell
    // special cases, which encoded the same cliff by name.
    let oversized = |s: usize| -> bool { estimate[s] > MEM_BUDGET / 2 };
    let (big, small): (Vec<usize>, Vec<usize>) = (0..segment_cells.len())
        .filter(|&s| args.only.is_none_or(|o| o == s))
        .partition(|&s| oversized(s));

    let prove_one = |s: usize| -> (usize, SegmentBundle) {
        let heads = head_specs(&segment_cells[s]);
        let read = |name: &str| {
            trace
                .cell(name)
                .unwrap_or_else(|e| panic!("trace cell {name}: {e}"))
        };
        let mut cells: Vec<flashprove::model::Cell> =
            segment_cells[s].iter().map(|n| read(n)).collect();
        for name in flashprove::gkr::driver::external_inputs(&segment_cells[s], &per_segment[s]) {
            if !segment_cells[s].iter().any(|c| c == &name) {
                cells.push(read(&name));
            }
        }
        let extra = openings[s].clone();
        eprintln!(
            "segment {s}/{}: {} cells, {} ops, {} links out, est {:.1} GB",
            segment_cells.len(),
            cells.len(),
            per_segment[s].len(),
            extra.len(),
            estimate[s] as f64 / (1u64 << 30) as f64
        );
        // One set per segment: a tensor is read, committed and dropped on demand.
        let mut set =
            flashprove::gkr::driver::WeightSet::from_file(&args.weights, Params::default())
                .unwrap_or_else(|e| panic!("weights {}: {e}", args.weights.display()));
        let t0 = std::time::Instant::now();
        let bundle = flashprove::gkr::driver::prove_segment_full(
            &per_segment[s],
            &cells,
            &mut set,
            &spec.dims,
            (args.digits, Fp::new(11), Fp::new(5), args.rec_q, args.eps),
            &bounds,
            Params::default(),
            &window,
            &heads,
            &extra,
        )
        .unwrap_or_else(|e: DriverError| panic!("segment {s}: {e:?}"));
        eprintln!("segment {s}: proved in {:.1}s", t0.elapsed().as_secs_f64());
        (s, bundle)
    };

    let t_all = std::time::Instant::now();
    let mut done: Vec<(usize, SegmentBundle)> = Vec::with_capacity(segment_cells.len());
    // The oversized segments first, alone.
    for &s in &big {
        done.push(prove_one(s));
    }
    // The rest, `--prover-threads` at a time.
    let next = std::sync::atomic::AtomicUsize::new(0);
    let workers = args.prover_threads.max(1).min(small.len().max(1));
    if !small.is_empty() {
        let rest: Vec<(usize, SegmentBundle)> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                handles.push(scope.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= small.len() {
                            break;
                        }
                        mine.push(prove_one(small[i]));
                    }
                    mine
                }));
            }
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect()
        });
        done.extend(rest);
    }
    eprintln!(
        "all {} segments in {:.1}s on {} thread(s) for {} of them",
        done.len(),
        t_all.elapsed().as_secs_f64(),
        workers,
        small.len()
    );
    done.sort_by_key(|(s, _)| *s);
    let segments: Vec<SegmentBundle> = done.into_iter().map(|(_, b)| b).collect();

    let file = ProvedModel {
        segments,
        window,
        bounds,
        head_token,
        head_max,
        output_pos,
        head_segment,
    };
    common::save_bin(&args.out, &file);
    println!("proof -> {}", args.out.display());
}
