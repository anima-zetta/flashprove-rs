//! Trace-**cell** segmentation on the stacked-WHIR commitment layer.
//!
//! [`crate::pcs::whir_stacked`] stacks *tables*; the op graph talks in *cells*
//! (`rows × cols` integer matrices from [`crate::model::Cell`]). This module is
//! the translation between the two, and it is the segmentation pipeline the
//! op-graph walk consumes:
//!
//! ```text
//!   trace.segments[s].cells
//!     -> one table per cell:  2^ceil(log2 rows) x cols, row-padded with zeros
//!     -> ONE stacked WHIR root for the whole segment
//!     -> a cell claim opens ALL its columns at one point (one opening batch)
//!     -> ONE WHIR proof per segment
//! ```
//!
//! Why one table per cell with `cols` columns instead of one flat vector:
//! a matrix cell is naturally a multilinear map over *rows*, so `x̃(z)` is the
//! `cols`-tuple of its column MLEs at `z`. Opening a cell is therefore one
//! batch over `0..cols`, which is what an op's sumcheck input claim needs.
//!
//! Row padding appends zeros, so the extra coordinates sit in the *high* index
//! bits. The point handed to the PCS stays in the project's LSB-first basis and
//! [`crate::pcs::whir_stacked`] prepends the padding coordinates.

use std::collections::HashMap;

use crate::field::sumcheck::{mle_eval, RoundPoly, RoundPoly3};
use crate::field::{Ext, Fp};
use crate::gkr::protocol::{concat, eq_partial, matrix_mle, round_poly3_mul, round_poly_product};
use crate::model::{Cell, WeightMatrix};
use crate::pcs::linear_claim::{self, LinearClaimProof, LinearH};
use crate::pcs::transcript::{Challenger, Transcript};
use crate::pcs::whir_stacked::{self, Committer, Params, SegmentProver};
use p3_field::PrimeCharacteristicRing;
use serde::{Deserialize, Serialize};

/// Signed integer to field element (the project's canonical conversion).
pub(crate) fn signed(x: i64) -> Fp {
    if x < 0 {
        -Fp::new(x.unsigned_abs())
    } else {
        Fp::new(x as u64)
    }
}

/// Variables of the padded row count: `ceil(log2 rows)`.
fn padded_m(rows: usize) -> usize {
    rows.next_power_of_two().trailing_zeros() as usize
}

/// Commit every weight tensor to its own WHIR root (the **pre-shared map**).
///
/// This is the commit phase's output, and it is what the verifier passes as
/// `published` to [`crate::gkr::driver::verify_segment_with_weights`]. The roots are
/// computed with the one-flat-column convention of
/// [`CellSegment::weight_segment`], so the prover's lazily committed tensors
/// reproduce them exactly.
///
/// Each tensor's witness is dropped as soon as its root is computed, so the commit
/// phase's peak memory is one tensor.
pub fn commit_weights_whir(
    weights: &[WeightMatrix],
    params: Params,
) -> Vec<(String, whir_stacked::SegmentCommitment)> {
    weights
        .iter()
        .map(|w| {
            let seg = CellSegment::weight_segment(w, params);
            (w.name.clone(), seg.commitment().clone())
        })
        .collect()
}

/// [`commit_weights_whir`] over the weights **file**: one tensor is read, committed and
/// dropped at a time, so the commit phase never holds the model.
///
/// The roots are a pure function of `(values, params)`, so this produces exactly what
/// [`commit_weights_whir`] produces — the same file the prover re-derives.
pub fn commit_weights_file(
    index: &crate::model::weights::WeightIndex,
    params: Params,
) -> std::io::Result<Vec<(String, whir_stacked::SegmentCommitment)>> {
    let mut out = Vec::new();
    for name in index.names() {
        let w = index.tensor(name)?;
        let seg = CellSegment::weight_segment(&w, params);
        out.push((name.clone(), seg.commitment().clone()));
    }
    Ok(out)
}

/// Public description of one committed cell.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CellMeta {
    pub name: String,
    /// Flat table height (before zero-padding to a power of two).
    pub rows: usize,
    /// Table width — `1` for a flattened cell.
    pub cols: usize,
    /// The cell's extent as the model states it (`seq × hidden`, `vocab`, …).
    /// The verifier needs these to resolve rows and heads; a flattened table's
    /// height alone cannot say.
    pub logical_rows: usize,
    pub logical_cols: usize,
}

impl CellMeta {
    /// Variables of the padded table (`ceil(log2 rows)`).
    pub fn m(&self) -> usize {
        padded_m(self.rows)
    }
}

/// The public half of a sealed cell segment.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CellSegmentCommitment {
    pub pcs: whir_stacked::SegmentCommitment,
    /// Cell table order; index is the cell id used by [`CellClaim::cell`].
    pub cells: Vec<CellMeta>,
}

impl CellSegmentCommitment {
    pub fn cell(&self, name: &str) -> Option<usize> {
        self.cells.iter().position(|c| c.name == name)
    }
}

/// A claim on one cell: a subset of its columns at one LSB-first point.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CellClaim {
    pub cell: usize,
    /// Column indices opened, in transcript order.
    pub cols: Vec<usize>,
    /// LSB-first, length = `CellMeta::m()`.
    pub point: Vec<Ext>,
    /// One value per entry of `cols`.
    pub values: Vec<Ext>,
}

/// Prover-side segment: sealed stack plus the cell name → table map.
pub struct CellSegment {
    prover: SegmentProver,
    cells: Vec<CellMeta>,
    /// Name → cell id, so the op graph does not scan the table list per lookup.
    ids: HashMap<String, usize>,
    /// Cell id → the PCS table it is packed into, and its first column inside it.
    ///
    /// Cells of equal arity share one table (one column each), so the verifier pays
    /// its per-table opening work a handful of times per segment instead of once per
    /// derived cell. Both sides derive the same map from the cell arities alone.
    table_of: Vec<usize>,
    col_of: Vec<usize>,
    claims: Vec<CellClaim>,
}

/// Cells of equal arity in the same table, `PACK_WIDTH` columns per table.
///
/// Deterministic in the cell arities and ids, so the verifier rebuilds it from
/// `CellSegmentCommitment::cells` without any extra wire data.
pub fn packing(metas: &[CellMeta]) -> (Vec<usize>, Vec<usize>) {
    const PACK_WIDTH: usize = 64;
    let mut order: Vec<usize> = (0..metas.len()).collect();
    order.sort_by_key(|&i| (metas[i].m(), i));
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut cur: Vec<usize> = Vec::new();
    for &i in &order {
        if cur.len() == PACK_WIDTH || cur.first().is_some_and(|&j| metas[j].m() != metas[i].m()) {
            groups.push(std::mem::take(&mut cur));
        }
        cur.push(i);
    }
    if !cur.is_empty() {
        groups.push(cur);
    }
    let mut table = vec![0usize; metas.len()];
    let mut col = vec![0usize; metas.len()];
    for (t, g) in groups.iter().enumerate() {
        for (c, &i) in g.iter().enumerate() {
            table[i] = t;
            col[i] = c;
        }
    }
    (table, col)
}

impl CellSegment {
    /// Seal from per-column field values (the path for cells that are not small
    /// integers, e.g. LogUp inverses and fingerprints).
    pub(crate) fn from_columns(
        metas: Vec<CellMeta>,
        columns: Vec<Vec<Vec<Fp>>>,
        params: Params,
    ) -> Self {
        assert_eq!(metas.len(), columns.len());
        let (table_of, col_of) = packing(&metas);
        let ntables = table_of.iter().copied().max().map_or(0, |t| t + 1);
        let mut per_table: Vec<(usize, Vec<Vec<Fp>>)> =
            (0..ntables).map(|_| (0, Vec::new())).collect();
        for (i, cols) in columns.into_iter().enumerate() {
            let t = table_of[i];
            per_table[t].0 = metas[i].m();
            per_table[t].1.extend(cols);
        }
        let mut c = Committer::new();
        for (m, cols) in per_table {
            c.add_table(m, cols);
        }
        Self {
            prover: c.seal(params),
            ids: metas
                .iter()
                .enumerate()
                .map(|(i, m)| (m.name.clone(), i))
                .collect(),
            cells: metas,
            table_of,
            col_of,
            claims: Vec::new(),
        }
    }

    /// Reserve every cell as one padded, `cols`-wide table and seal the segment.
    pub fn seal(cells: &[Cell], params: Params) -> Self {
        let mut metas = Vec::with_capacity(cells.len());
        let mut tables = Vec::with_capacity(cells.len());
        for cell in cells {
            let col_values: Vec<Vec<Fp>> = (0..cell.cols)
                .map(|j| {
                    let n = 1usize << padded_m(cell.rows);
                    let mut col = Fp::zero_vec(n);
                    for i in 0..cell.rows {
                        col[i] = signed(cell.values[i * cell.cols + j]);
                    }
                    col
                })
                .collect();
            metas.push(CellMeta {
                name: cell.name.clone(),
                rows: cell.rows,
                cols: cell.cols,
                logical_rows: cell.rows,
                logical_cols: cell.cols,
            });
            tables.push(col_values);
        }
        Self::from_columns(metas, tables, params)
    }

    /// Metadata of a cell (panics on an out-of-range id).
    pub fn cells_meta(&self, cell: usize) -> &CellMeta {
        &self.cells[cell]
    }

    /// The prover for one weight tensor as a **one-flat-column** table.
    ///
    /// This is the pre-shared convention: the commit phase and the prover must agree
    /// on it, or the roots they compute differ and `check_preshared` rejects every
    /// weight claim. Values are signed integers widened to the base field, padded to
    /// a power of two.
    pub fn weight_segment(w: &WeightMatrix, params: Params) -> SegmentProver {
        let n = w.values.len().next_power_of_two();
        let m = n.trailing_zeros() as usize;
        let mut col = Fp::zero_vec(n);
        for (i, &v) in w.values.iter().enumerate() {
            col[i] = signed(v as i64);
        }
        let mut c = Committer::new();
        c.add_table(m, vec![col]);
        c.seal(params)
    }

    /// Seal **one weight tensor** as its own stacked root, without materialising
    /// an `i64` copy of it. The commit phase pre-shares the resulting root; the
    /// prove phase re-derives it (the root is a pure function of the values).
    pub fn seal_weight(w: &WeightMatrix, params: Params) -> Self {
        Self::seal_weights(std::slice::from_ref(&w), params)
    }

    /// Seal several weight tensors as one stack (use when the tensors a segment
    /// consumes are known before the walk starts).
    pub fn seal_weights(ws: &[&WeightMatrix], params: Params) -> Self {
        let mut c = Committer::new();
        let mut metas = Vec::with_capacity(ws.len());
        for w in ws {
            let m = padded_m(w.rows);
            let n = 1usize << m;
            let cols: Vec<Vec<Fp>> = (0..w.cols)
                .map(|j| {
                    let mut col = Fp::zero_vec(n);
                    for i in 0..w.rows {
                        col[i] = signed(w.values[i * w.cols + j] as i64);
                    }
                    col
                })
                .collect();
            c.add_table(m, cols);
            metas.push(CellMeta {
                name: w.name.clone(),
                rows: w.rows,
                cols: w.cols,
                logical_rows: w.rows,
                logical_cols: w.cols,
            });
        }
        Self {
            prover: c.seal(params),
            ids: metas
                .iter()
                .enumerate()
                .map(|(i, m)| (m.name.clone(), i))
                .collect(),
            // Weight tensors stay one table each: `column_logical` and the weight
            // proofs address them by table id.
            table_of: (0..metas.len()).collect(),
            col_of: vec![0; metas.len()],
            cells: metas,
            claims: Vec::new(),
        }
    }

    pub fn commitment(&self) -> CellSegmentCommitment {
        CellSegmentCommitment {
            pcs: self.prover.commitment().clone(),
            cells: self.cells.clone(),
        }
    }

    pub fn claims(&self) -> &[CellClaim] {
        &self.claims
    }

    /// The id of `name`, panicking when the segment does not hold it.
    pub fn id(&self, name: &str) -> usize {
        *self
            .ids
            .get(name)
            .unwrap_or_else(|| panic!("unknown cell `{name}`"))
    }

    /// Logical column values (unpadded length `1 << m`).
    pub fn values(&self, cell: usize, col: usize) -> Vec<Fp> {
        let mut c = self
            .prover
            .column(self.table_of[cell], self.col_of[cell] + col);
        c.truncate(1usize << self.cells[cell].m());
        c
    }

    /// Record a claim of columns `cols` of `cell` at `point`, returning the values.
    pub fn claim_id(&mut self, cell: usize, cols: &[usize], point: &[Ext]) -> Vec<Ext> {
        let pcs_cols: Vec<usize> = cols.iter().map(|&c| self.col_of[cell] + c).collect();
        let values = self.prover.claim(self.table_of[cell], &pcs_cols, point);
        self.claims.push(CellClaim {
            cell,
            cols: cols.to_vec(),
            point: point.to_vec(),
            values: values.clone(),
        });
        values
    }

    /// Record a claim of every column of `name` at `point`, returning the values.
    pub fn claim(&mut self, name: &str, point: &[Ext]) -> Vec<Ext> {
        let id = self.id(name);
        let cols: Vec<usize> = (0..self.cells[id].cols).collect();
        self.claim_id(id, &cols, point)
    }

    /// Record a claim of a *subset* of `name`'s columns (e.g. one head's slice).
    pub fn claim_cols(&mut self, name: &str, cols: &[usize], point: &[Ext]) -> Vec<Ext> {
        let id = self.id(name);
        self.claim_id(id, cols, point)
    }

    /// One WHIR proof for every claim of this segment.
    pub fn prove(self, ch: &mut Challenger) -> whir_stacked::Proof {
        self.prover.prove(ch)
    }

    /// Record the linear claim `⟨h, col⟩ = b` for one column of `name`.
    ///
    /// This is the replacement for the FRI constant-coefficient bridge: the
    /// claim is reduced by a quadratic sumcheck to one MLE opening `ṽ(z)`, which
    /// is recorded on the same segment and paid for by the same WHIR proof.
    ///
    /// `h` must already be padded to the table's arity (use [`LinearH::Dense`] of
    /// length `2^m`); returns the claim value `b` and the sumcheck proof.
    pub fn claim_linear(
        &mut self,
        name: &str,
        col: usize,
        h: &LinearH,
        tr: &mut Transcript,
    ) -> (Ext, LinearClaimProof) {
        let id = self.id(name);
        self.claim_linear_id(id, col, h, tr)
    }

    /// Same as [`Self::claim_linear_id`], over a **view** of the cell.
    ///
    /// The sumcheck runs on the view's logical vector; the resulting opening is
    /// recorded at `view.point(z)`, so the whole cell is opened once at a point
    /// whose extra coordinates are Boolean.
    pub fn claim_linear_view(
        &mut self,
        cell: usize,
        view: &View,
        h: &LinearH,
        tr: &mut Transcript,
    ) -> (Ext, LinearClaimProof) {
        let m = self.cells[cell].m();
        let bits = view.bits(m);
        assert_eq!(h.len(), 1usize << bits, "h must match the view's arity");

        let mut col = self.prover.column(self.table_of[cell], self.col_of[cell]);
        col.truncate(1usize << m);
        let v = view.values(&col, m);
        assert_eq!(v.len(), 1usize << bits);

        let (proof, z, b) = linear_claim::prove(&v, h, tr);
        let point = view.point(&z, m);
        let opened = self
            .prover
            .claim(self.table_of[cell], &[self.col_of[cell]], &point);
        self.claims.push(CellClaim {
            cell,
            cols: vec![0],
            point,
            values: opened,
        });
        (b, proof)
    }

    /// Record an opening of a **view** of `cell` at the logical point `z`.
    ///
    /// [`Self::claim_id`] evaluates the cell's whole `2^m`-entry MLE; when the point
    /// pins the coordinates outside the view to Boolean values, the MLE collapses to
    /// the view's `2^bits` slice, which is what this evaluates.
    pub fn claim_id_view(&mut self, cell: usize, view: &View, z: &[Ext]) -> Vec<Ext> {
        let m = self.cells[cell].m();
        assert_eq!(view.bits(m), z.len(), "view arity");
        let mut col = self.prover.column(self.table_of[cell], self.col_of[cell]);
        col.truncate(1usize << m);
        let v = view.values(&col, m);
        let value: Ext = v
            .iter()
            .enumerate()
            .map(|(j, &x)| crate::field::eq(z, j) * Ext::from(x))
            .sum();
        let point = view.point(z, m);
        self.prover.claim_value(
            self.table_of[cell],
            &[self.col_of[cell]],
            &point,
            vec![value],
        );
        self.claims.push(CellClaim {
            cell,
            cols: vec![0],
            point,
            values: vec![value],
        });
        vec![value]
    }

    /// Same as [`Self::claim_linear`], addressed by cell id.
    pub fn claim_linear_id(
        &mut self,
        id: usize,
        col: usize,
        h: &LinearH,
        tr: &mut Transcript,
    ) -> (Ext, LinearClaimProof) {
        let n = 1usize << self.cells[id].m();
        assert_eq!(h.len(), n, "`h` must be padded to the cell's column length");

        let v: Vec<Fp> = {
            let mut c = self.prover.column(self.table_of[id], self.col_of[id] + col);
            // The stored column is padded up to the first folding round; the claim
            // runs over the cell's *logical* cube and the PCS pads the point back.
            c.truncate(n);
            c
        };
        assert_eq!(v.len(), n);
        let (proof, z, b) = linear_claim::prove(&v, h, tr);
        // The sumcheck leaves one point evaluation to open on this same segment.
        let opened = self
            .prover
            .claim(self.table_of[id], &[self.col_of[id] + col], &z);
        self.claims.push(CellClaim {
            cell: id,
            cols: vec![col],
            point: z,
            values: opened,
        });
        (b, proof)
    }
}

/// Replay a linear claim's sumcheck, returning `(z, claim_final)`.
pub fn linear_verify(
    proof: &LinearClaimProof,
    b: Ext,
    tr: &mut Transcript,
) -> Option<(Vec<Ext>, Ext)> {
    linear_claim::verify(proof, b, tr)
}

/// The terminal identity of a linear claim, given the PCS opening `ṽ(z)`.
pub fn linear_finish(h: &LinearH, z: &[Ext], claim: Ext, v_at_z: Ext) -> bool {
    linear_claim::finish(h, z, claim, v_at_z)
}

/// The value a cell claim opened at exactly `point` (verifier side).
///
/// Linear claims and point claims share the `CellClaim` list, so a verifier can
/// find the opening the prover recorded for the reduced sumcheck point.
pub fn claim_value_at(
    commitment: &CellSegmentCommitment,
    claims: &crate::gkr::segment::Claims<'_>,
    name: &str,
    point: &[Ext],
) -> Option<Ext> {
    let cell = commitment.cell(name)?;
    claim_value_at_id(commitment, claims, cell, point)
}

/// Same, addressed by cell id.
pub fn claim_value_at_id(
    commitment: &CellSegmentCommitment,
    claims: &crate::gkr::segment::Claims<'_>,
    cell: usize,
    point: &[Ext],
) -> Option<Ext> {
    claim_value_at_col(commitment, claims, cell, 0, point)
}

/// A segment's claim list plus the `cell → claims` index the verifier looks values up
/// through.
///
/// Lookups were a linear scan of every claim, which is quadratic in a segment with
/// tens of thousands of them; the index makes them proportional to the claims on the
/// one cell being opened.
pub struct Claims<'a> {
    raw: &'a [CellClaim],
    by_cell: Vec<Vec<usize>>,
}

impl<'a> Claims<'a> {
    pub fn new(raw: &'a [CellClaim]) -> Self {
        let mut by_cell: Vec<Vec<usize>> = Vec::new();
        for (i, c) in raw.iter().enumerate() {
            if by_cell.len() <= c.cell {
                by_cell.resize(c.cell + 1, Vec::new());
            }
            by_cell[c.cell].push(i);
        }
        Self { raw, by_cell }
    }

    pub fn as_slice(&self) -> &'a [CellClaim] {
        self.raw
    }

    /// The claim indices recorded on `cell`.
    pub fn on(&self, cell: usize) -> &[usize] {
        self.by_cell.get(cell).map(|v| v.as_slice()).unwrap_or(&[])
    }
}

impl std::ops::Deref for Claims<'_> {
    type Target = [CellClaim];
    fn deref(&self) -> &[CellClaim] {
        self.raw
    }
}

/// The value a claim recorded for `cell`'s column `col` at `point`.
pub fn claim_value_at_col(
    commitment: &CellSegmentCommitment,
    claims: &crate::gkr::segment::Claims<'_>,
    cell: usize,
    col: usize,
    point: &[Ext],
) -> Option<Ext> {
    commitment.cells.get(cell)?;
    claims
        .on(cell)
        .iter()
        .map(|&i| &claims.as_slice()[i])
        .find(|c| c.point == point && c.cols.as_slice() == [col])
        .map(|c| c.values[0])
}

/// Plans a segment's tables by name, then seals them.
///
/// The op walk needs this because a stacked commitment is sealed **before** any
/// claim: tables that an op derives (`h = x⊙γ`, `y = h·inv_q`, the softmax
/// denominator, …) must exist when the root is built. Two passes use it:
///
/// ```text
///   pass 1  plan:  cells.cell("h", rows, cols, h_values)   // reserve + write
///   seal:          let seg = cells.seal(params);
///   pass 2  claim: seg.claim("h", &point)
/// ```
///
/// Insertion is **idempotent by name** and first-writer-wins, so two passes that
/// derive the same cell independently agree, and a cell read by several ops is
/// written once.
#[derive(Default)]
pub struct SegmentCells {
    metas: Vec<CellMeta>,
    tables: Vec<Vec<Vec<Fp>>>,
    ids: HashMap<String, usize>,
}

impl SegmentCells {
    pub fn new() -> Self {
        Self::default()
    }

    /// Reserve (and write) an integer-valued table. Returns its cell id; an
    /// existing name keeps its first value and id.
    pub fn cell(&mut self, name: &str, rows: usize, cols: usize, values: Vec<i64>) -> usize {
        if values.len() != rows * cols {
            eprintln!(
                "cell `{name}`: {rows} x {cols} = {} but {} values",
                rows * cols,
                values.len()
            );
        }
        assert_eq!(values.len(), rows * cols, "cell length");
        let n = 1usize << padded_m(rows);
        let columns: Vec<Vec<Fp>> = (0..cols)
            .map(|j| {
                let mut col = Fp::zero_vec(n);
                for i in 0..rows {
                    col[i] = signed(values[i * cols + j]);
                }
                col
            })
            .collect();
        self.push(name, rows, cols, columns)
    }

    /// Reserve (and write) a field-valued table (fingerprints, inverses, …).
    pub fn cell_fp(&mut self, name: &str, rows: usize, cols: usize, values: Vec<Fp>) -> usize {
        assert_eq!(values.len(), rows * cols, "cell length");
        let n = 1usize << padded_m(rows);
        let columns: Vec<Vec<Fp>> = (0..cols)
            .map(|j| {
                let mut col = Fp::zero_vec(n);
                for i in 0..rows {
                    col[i] = values[i * cols + j];
                }
                col
            })
            .collect();
        self.push(name, rows, cols, columns)
    }

    /// Reserve a cell **flattened to one column** of `rows·cols` entries, keeping the
    /// logical extents in the metadata.
    pub fn cell_logical(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
        values: Vec<i64>,
    ) -> usize {
        if values.len() != rows * cols {
            eprintln!(
                "cell `{name}`: {rows} x {cols} = {} but {} values",
                rows * cols,
                values.len()
            );
        }
        assert_eq!(values.len(), rows * cols, "cell length");
        let n = rows * cols;
        let d = n.next_power_of_two();
        let mut col = Fp::zero_vec(d);
        for (i, &v) in values.iter().enumerate() {
            col[i] = signed(v);
        }
        let id = self.push(name, n, 1, vec![col]);
        if let Some(m) = self.metas.get_mut(id) {
            m.logical_rows = rows;
            m.logical_cols = cols;
        }
        id
    }

    fn push(&mut self, name: &str, rows: usize, cols: usize, columns: Vec<Vec<Fp>>) -> usize {
        if let Some(&id) = self.ids.get(name) {
            return id;
        }
        let id = self.metas.len();
        self.metas.push(CellMeta {
            name: name.to_string(),
            rows,
            cols,
            logical_rows: rows,
            logical_cols: cols,
        });
        self.tables.push(columns);
        self.ids.insert(name.to_string(), id);
        id
    }

    /// The id of `name`, if planned.
    pub fn id(&self, name: &str) -> Option<usize> {
        self.ids.get(name).copied()
    }

    pub fn len(&self) -> usize {
        self.metas.len()
    }

    pub fn is_empty(&self) -> bool {
        self.metas.is_empty()
    }

    /// Seal every planned cell into one stacked segment.
    pub fn seal(self, params: Params) -> CellSegment {
        CellSegment::from_columns(self.metas, self.tables, params)
    }
}

/// A pointwise-sum claim: `out = Σ inputs`, cell by cell.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AddSegmentProof {
    pub out: usize,
    pub b_out: Ext,
    pub c_out: LinearClaimProof,
    pub inputs: Vec<(usize, Ext, LinearClaimProof)>,
}

/// Claim `out = Σ inputs` pointwise.
///
/// One random linear combination `r` turns the `n` pointwise identities into the
/// single base-field identity `⟨r, out⟩ = Σ_i ⟨r, in_i⟩`, and each side is then a
/// [`LinearH::Dense`] linear claim (one sumcheck + one opening per operand).
pub fn claim_add(
    seg: &mut CellSegment,
    out: usize,
    inputs: &[usize],
    tr: &mut Transcript,
) -> AddSegmentProof {
    let n = 1usize << seg.cells[out].m();
    tr.observe_val(Fp::new(out as u64));
    for &i in inputs {
        tr.observe_val(Fp::new(i as u64));
    }
    let h = crate::pcs::linear_claim::sample(n, tr);

    let (b_out, c_out) = seg.claim_linear_id(out, 0, &h, tr);
    let mut terms = Vec::with_capacity(inputs.len());
    for &i in inputs {
        let (b, c) = seg.claim_linear_id(i, 0, &h, tr);
        terms.push((i, b, c));
    }
    // No prover-side assertion on `b_out == Σ b`: a wrong witness must produce a
    // proof the verifier rejects, not a panic.

    AddSegmentProof {
        out,
        b_out,
        c_out,
        inputs: terms,
    }
}

/// Verify a [`AddSegmentProof`].
pub fn verify_add(
    commitment: &CellSegmentCommitment,
    claims: &crate::gkr::segment::Claims<'_>,
    proof: &AddSegmentProof,
    tr: &mut Transcript,
) -> bool {
    let Some(meta) = commitment.cells.get(proof.out) else {
        return false;
    };
    let n = 1usize << meta.m();
    if proof
        .inputs
        .iter()
        .any(|(i, _, _)| *i >= commitment.cells.len())
    {
        return false;
    }

    tr.observe_val(Fp::new(proof.out as u64));
    for (i, _, _) in &proof.inputs {
        tr.observe_val(Fp::new(*i as u64));
    }
    let h = crate::pcs::linear_claim::sample(n, tr);

    let Some((z, cf)) = linear_verify(&proof.c_out, proof.b_out, tr) else {
        return false;
    };
    let Some(v) = claim_value_at_id(commitment, claims, proof.out, &z) else {
        return false;
    };
    if !linear_finish(&h, &z, cf, v) {
        return false;
    }

    let mut sum = Ext::ZERO;
    for (i, b, c) in &proof.inputs {
        let Some((z, cf)) = linear_verify(c, *b, tr) else {
            return false;
        };
        let Some(v) = claim_value_at_id(commitment, claims, *i, &z) else {
            return false;
        };
        if !linear_finish(&h, &z, cf, v) {
            return false;
        }
        sum += *b;
    }
    proof.b_out == sum
}

/// A sum-of-squares claim `Σ_i x[i]² = s`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SumSquaresProof {
    pub x: usize,
    pub d: usize,
    pub sum: Ext,
    pub rounds: Vec<RoundPoly>,
}

/// Claim `Σ_i x[i]²`, the RMSNorm denominator.
///
/// This replaces the `x2 = x⊙x` table plus an all-halves point evaluation: a
/// single degree-2 sumcheck over `x(t)²` ends at `x(z)` and needs no auxiliary
/// commitment.
pub fn claim_sum_squares(seg: &mut CellSegment, x: usize, tr: &mut Transcript) -> SumSquaresProof {
    let d = seg.cells[x].m();
    tr.observe_val(Fp::new(x as u64));

    let mut xf: Vec<Ext> = seg.values(x, 0).into_iter().map(Ext::from).collect();
    let sum: Ext = xf.iter().map(|&v| v * v).sum();

    let mut rounds = Vec::with_capacity(d);
    let mut z = Vec::with_capacity(d);
    for _ in 0..d {
        // g(t) = Σ_{j'} (x₀ + t·Δ)².
        let (mut p0, mut p1, mut p2) = (Ext::ZERO, Ext::ZERO, Ext::ZERO);
        for j in 0..xf.len() / 2 {
            let x0 = xf[2 * j];
            let dx = xf[2 * j + 1] - x0;
            p0 += x0 * x0;
            p1 += Ext::from(Fp::new(2)) * x0 * dx;
            p2 += dx * dx;
        }
        let g = RoundPoly([p0, p1, p2]);
        for &coef in &g.0 {
            tr.observe_ext(coef);
        }
        let r = tr.sample_ext();
        rounds.push(g);
        z.push(r);

        let half = xf.len() / 2;
        for j in 0..half {
            xf[j] = xf[2 * j] + r * (xf[2 * j + 1] - xf[2 * j]);
        }
        xf.truncate(half);
    }

    seg.claim_id(x, &[0], &z);

    SumSquaresProof { x, d, sum, rounds }
}

/// Verify a [`SumSquaresProof`].
pub fn verify_sum_squares(
    commitment: &CellSegmentCommitment,
    claims: &crate::gkr::segment::Claims<'_>,
    proof: &SumSquaresProof,
    tr: &mut Transcript,
) -> bool {
    if commitment.cells.get(proof.x).is_none() || proof.rounds.len() != proof.d {
        return false;
    }
    tr.observe_val(Fp::new(proof.x as u64));

    let mut claim = proof.sum;
    let mut z = Vec::with_capacity(proof.d);
    for g in &proof.rounds {
        if g.eval(Ext::ZERO) + g.eval(Ext::ONE) != claim {
            return false;
        }
        for &coef in &g.0 {
            tr.observe_ext(coef);
        }
        let r = tr.sample_ext();
        claim = g.eval(r);
        z.push(r);
    }

    let Some(v) = claim_value_at_id(commitment, claims, proof.x, &z) else {
        return false;
    };
    v * v == claim
}

/// An opening of a **pre-shared weight tensor** at a point.
///
/// This is the (c) mechanism: a weight operand is opened against its own root, so
/// no bytes of it are duplicated into any activation segment. The tensor's proof is
/// kept per *tensor* (one WHIR proof covering every claim made on it), not per op,
/// so a layer pays one weight proof per matrix rather than one per claim.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WeightOpen {
    pub name: String,
    /// The table id inside the weight's own segment.
    pub cell: usize,
    pub point: Vec<Ext>,
    pub value: Ext,
}

/// `C = W·B` with `W` a pre-shared weight tensor (step 5 of the port).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MatmulWeightProof {
    pub ln: usize,
    pub lm: usize,
    pub lp: usize,
    /// The activation operands.
    pub b: usize,
    pub c: usize,
    pub rounds: Vec<RoundPoly>,
    pub a_val: Ext,
    pub b_val: Ext,
    pub c_val: Ext,
    /// `W`'s opening, on its own root.
    pub w: WeightOpen,
}

/// Claim `C = W·B` with the weight read from its own segment.
///
/// Same sumcheck as [`claim_matmul`]; the only difference is where the three
/// surviving evaluations are opened: `W`'s on the weight root, `B`/`C`'s on the
/// activation segment. No weight bytes enter the activation stack.
///
/// The three operands are laid out logically as `A = W[n][k]` (weight row-major),
/// `B = X[t][k]` read **transposed** as `[k][t]`, and `C = Y[t][n]` read transposed
/// as `[n][t]`, where `t` is the batch (sequence) index. `ln`, `lm`, `lp` are the
/// arities of `n`, `k`, `t`, so a single batched matmul is one claim:
///
/// ```text
///   p[k] = Σ_n r̃(n)·W[n][k]        O(N·K)
///   q[k] = Σ_t s̃(t)·X[t][k]        O(L·K)
///   c    = Σ_{t,n} r̃(n)s̃(t)·Y[t][n]  O(L·N)
/// ```
///
/// i.e. one pass over the data — never the `2^lm`-fold `matrix_mle` sweep.
#[allow(clippy::too_many_arguments)]
pub fn claim_matmul_weight(
    seg: &mut CellSegment,
    weight: &mut SegmentProver,
    weight_cell: usize,
    w_view: &View,
    (b, c): (usize, usize),
    (b_view, c_view): (&View, &View),
    weight_name: &str,
    tr: &mut Transcript,
    (ln, lm, lp): (usize, usize, usize),
) -> MatmulWeightProof {
    for id in [b, c] {
        tr.observe_val(Fp::new(id as u64));
    }
    tr.observe_val(Fp::new(weight_cell as u64));

    let r: Vec<Ext> = (0..ln).map(|_| tr.sample_ext()).collect();
    let s: Vec<Ext> = (0..lp).map(|_| tr.sample_ext()).collect();

    let to_ext = |v: Vec<Fp>| -> Vec<Ext> { v.into_iter().map(Ext::from).collect() };
    let (m_w, m_b, m_c) = (
        weight.table_m(weight_cell),
        seg.cells_meta(b).m(),
        seg.cells_meta(c).m(),
    );
    assert_eq!(w_view.bits(m_w), ln + lm, "W view dimensions");
    assert_eq!(b_view.bits(m_b), lm + lp, "B view dimensions");
    assert_eq!(c_view.bits(m_c), ln + lp, "C view dimensions");

    let bv = to_ext(b_view.values(&seg.values(b, 0), m_b));
    let cv = to_ext(c_view.values(&seg.values(c, 0), m_c));
    assert_eq!(bv.len(), 1 << (lm + lp), "B dimensions");
    assert_eq!(cv.len(), 1 << (ln + lp), "C dimensions");

    let c_val = matrix_mle(&cv, &r, &s);
    drop(cv);

    // p[k] = Ã(r,k): contract the weight's rows against `r`. One pass over the
    // weight, in base-field values (no `Ext` copy of a whole tensor).
    let wv = {
        let column = weight.column_logical(weight_cell, 0);
        match w_view {
            View::Whole => column,
            _ => w_view.values(&column, m_w),
        }
    };
    assert_eq!(wv.len(), 1 << (ln + lm), "W dimensions");
    // CPU: measured ~4 ns per multiply-add here, and the GPU formulation (one thread
    // per column, a 2^ln-long serial chain) is no faster — see `backend::contract`.
    let mut p = vec![Ext::ZERO; 1 << lm];
    for (n, rn) in (0..(1usize << ln))
        .map(|n| (n, crate::field::eq(&r, n)))
        .filter(|&(_, rn)| rn != Ext::ZERO)
    {
        let base = n << lm;
        for k in 0..(1 << lm) {
            p[k] += rn * Ext::from(wv[base + k]);
        }
    }
    drop(wv);

    // q[k] = B̃(k,s): contract the batch axis of `B` against `s`.
    let eq_s: Vec<Ext> = (0..(1usize << lp))
        .map(|t| crate::field::eq(&s, t))
        .collect();
    let mut q = vec![Ext::ZERO; 1 << lm];
    for (k, qk) in q.iter_mut().enumerate() {
        let base = k << lp;
        for (t, &et) in eq_s.iter().enumerate() {
            *qk += et * bv[base + t];
        }
    }
    drop(bv);

    let mut kstar = Vec::with_capacity(lm);
    let mut rounds = Vec::with_capacity(lm);
    for i in 0..lm {
        let round = round_poly_product(&p, &q, lm, i, &kstar);
        for coeff in &round.0 {
            tr.observe_ext(*coeff);
        }
        let ri = tr.sample_ext();
        rounds.push(round);
        kstar.push(ri);
    }

    let a_val = mle_eval(&p, &kstar);
    let b_val = mle_eval(&q, &kstar);

    let a_point = w_view.point(&concat(&kstar, &r), m_w);
    let opened_a = weight.claim(weight_cell, &[0], &a_point);
    let opened_b = seg.claim_id_view(b, b_view, &concat(&s, &kstar))[0];
    let opened_c = seg.claim_id_view(c, c_view, &concat(&s, &r))[0];
    assert_eq!(opened_a[0], a_val, "W opening matches the sumcheck");
    assert_eq!(opened_b, b_val, "B opening matches the sumcheck");
    assert_eq!(opened_c, c_val, "C opening matches the sumcheck");

    MatmulWeightProof {
        ln,
        lm,
        lp,
        b,
        c,
        rounds,
        a_val,
        b_val,
        c_val,
        w: WeightOpen {
            name: weight_name.to_string(),
            cell: weight_cell,
            point: a_point,
            value: a_val,
        },
    }
}

/// Verify a [`MatmulWeightProof`].
#[allow(clippy::too_many_arguments)]
pub fn verify_matmul_weight(
    commitment: &CellSegmentCommitment,
    claims: &crate::gkr::segment::Claims<'_>,
    w_com: &whir_stacked::SegmentCommitment,
    w_proof: &whir_stacked::Proof,
    w_view: &View,
    (b_view, c_view): (&View, &View),
    proof: &MatmulWeightProof,
    tr: &mut Transcript,
) -> bool {
    let (b, c) = (proof.b, proof.c);
    let Some(m_w) = w_com.tables.get(proof.w.cell).map(|t| t.m) else {
        return false;
    };
    let (Some(m_b), Some(m_c)) = (
        commitment.cells.get(b).map(|c| c.m()),
        commitment.cells.get(c).map(|c| c.m()),
    ) else {
        return false;
    };
    let (ln, lm, lp) = (proof.ln, proof.lm, proof.lp);
    if w_view.bits(m_w) != ln + lm || b_view.bits(m_b) != lm + lp || c_view.bits(m_c) != ln + lp {
        return false;
    }
    for id in [b, c] {
        tr.observe_val(Fp::new(id as u64));
    }
    tr.observe_val(Fp::new(proof.w.cell as u64));

    let r: Vec<Ext> = (0..ln).map(|_| tr.sample_ext()).collect();
    let s: Vec<Ext> = (0..lp).map(|_| tr.sample_ext()).collect();
    if proof.rounds.len() != lm {
        return false;
    }

    let mut claim = proof.c_val;
    let mut kstar = Vec::with_capacity(lm);
    for round in &proof.rounds {
        if round.eval(Ext::ZERO) + round.eval(Ext::ONE) != claim {
            return false;
        }
        for coeff in &round.0 {
            tr.observe_ext(*coeff);
        }
        let ri = tr.sample_ext();
        kstar.push(ri);
        claim = round.eval(ri);
    }
    if claim != proof.a_val * proof.b_val {
        return false;
    }

    if claim_value_at_id(
        commitment,
        claims,
        b,
        &b_view.point(&concat(&s, &kstar), m_b),
    ) != Some(proof.b_val)
        || claim_value_at_id(commitment, claims, c, &c_view.point(&concat(&s, &r), m_c))
            != Some(proof.c_val)
    {
        return false;
    }

    // `W`'s opening against its own root.
    let w_claim = whir_stacked::Claim {
        table: proof.w.cell,
        cols: vec![0],
        point: proof.w.point.clone(),
        values: vec![proof.w.value],
    };
    whir_stacked::verify(
        w_com,
        &[w_claim],
        w_proof,
        &mut crate::pcs::transcript::new_challenger(),
    )
}

/// One chunk of a row-chunked weight, with the chunk index that fixes its `eq`
/// weight in the composition.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ChunkOpen {
    pub chunk: usize,
    pub open: WeightOpen,
}

/// A pointwise-product claim `c = a ⊙ b` over committed cells.
///
/// `c: None` means the target is the **public all-ones vector** (`a⊙b = 1
///` pointwise), which is what a LogUp inverse check needs; the verifier then
/// needs no opening for the target because it knows every entry is `1`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MulSegmentProof {
    pub a: usize,
    pub b: usize,
    pub c: Option<usize>,
    pub d: usize,
    /// The evaluation point of the target (re-derived from the transcript).
    pub r: Vec<Ext>,
    /// The sumcheck's terminal point (likewise re-derived).
    pub istar: Vec<Ext>,
    pub c_val: Ext,
    pub a_val: Ext,
    pub b_val: Ext,
    pub rounds: Vec<RoundPoly3>,
    /// The point the `b` operand was opened at, when it is a broadcast vector and
    /// so is not evaluated at `istar`. `None` for the ordinary pointwise claim.
    #[serde(default)]
    pub b_point: Option<Vec<Ext>>,
}

/// Claim `c[i] = a[i]·b[i]` pointwise.
///
/// **Not** a zero-sum check. `Σ(a·b − c) = 0` is satisfied by any `c` that differs
/// from `a⊙b` in compensating places, so it proves nothing. The sound form picks
/// a random `r` and proves
///
/// ```text
///   c̃(r) = Σ_i eq(r,i)·a[i]·b[i]
/// ```
///
/// by a degree-3 sumcheck (`eq` is multilinear, `a·b` bilinear) ending at
/// `eq(r,z)·a(z)·b(z)`. `c̃(r) = (a⊙b)̃(r)` at a random `r` is a
/// Schwartz–Zippel check of the vector identity `c = a⊙b`.
pub fn claim_mul(
    seg: &mut CellSegment,
    (a, b, c): (usize, usize, usize),
    tr: &mut Transcript,
) -> MulSegmentProof {
    claim_mul_impl(seg, a, b, Some(c), tr)
}

/// Claim `a[i]·b[i] = 1` pointwise against the public all-ones vector.
pub fn claim_mul_ones(
    seg: &mut CellSegment,
    (a, b): (usize, usize),
    tr: &mut Transcript,
) -> MulSegmentProof {
    claim_mul_impl(seg, a, b, None, tr)
}

fn claim_mul_impl(
    seg: &mut CellSegment,
    a: usize,
    b: usize,
    c: Option<usize>,
    tr: &mut Transcript,
) -> MulSegmentProof {
    let d = seg.cells[a].m();
    assert_eq!(seg.cells[b].m(), d, "mul operands must share an arity");
    if let Some(c) = c {
        assert_eq!(seg.cells[c].m(), d, "mul operands must share an arity");
    }
    for id in [a, b] {
        tr.observe_val(Fp::new(id as u64));
    }
    if let Some(c) = c {
        tr.observe_val(Fp::new(c as u64));
    }

    let to_ext = |v: Vec<Fp>| -> Vec<Ext> { v.into_iter().map(Ext::from).collect() };
    let af = to_ext(seg.values(a, 0));
    let bf = to_ext(seg.values(b, 0));

    let r: Vec<Ext> = (0..d).map(|_| tr.sample_ext()).collect();
    let c_val = match c {
        Some(c) => mle_eval(&to_ext(seg.values(c, 0)), &r),
        None => Ext::ONE,
    };

    let mut rounds = Vec::with_capacity(d);
    let mut istar = Vec::with_capacity(d);
    for j in 0..d {
        let round = round_poly3_mul(&af, &bf, &r, d, j, &istar);
        for coeff in &round.0 {
            tr.observe_ext(*coeff);
        }
        let rj = tr.sample_ext();
        rounds.push(round);
        istar.push(rj);
    }

    let a_val = mle_eval(&af, &istar);
    let b_val = mle_eval(&bf, &istar);
    seg.claim_id(a, &[0], &istar);
    seg.claim_id(b, &[0], &istar);
    if let Some(c) = c {
        seg.claim_id(c, &[0], &r);
    }

    MulSegmentProof {
        a,
        b,
        c,
        d,
        r,
        istar,
        c_val,
        a_val,
        b_val,
        rounds,
        b_point: None,
    }
}

/// Verify a [`MulSegmentProof`].
pub fn verify_mul(
    commitment: &CellSegmentCommitment,
    claims: &crate::gkr::segment::Claims<'_>,
    proof: &MulSegmentProof,
    tr: &mut Transcript,
) -> bool {
    if proof.b_point.is_some() {
        return false;
    }
    let (a, b, d) = (proof.a, proof.b, proof.d);
    let Some(ma) = commitment.cells.get(a) else {
        return false;
    };
    if commitment.cells.get(b).is_none()
        || ma.m() != d
        || proof.rounds.len() != d
        || proof.r.len() != d
        || proof.istar.len() != d
    {
        return false;
    }
    if let Some(c) = proof.c {
        if commitment.cells.get(c).is_none() {
            return false;
        }
    }
    for id in [a, b] {
        tr.observe_val(Fp::new(id as u64));
    }
    if let Some(c) = proof.c {
        tr.observe_val(Fp::new(c as u64));
    }

    let r: Vec<Ext> = (0..d).map(|_| tr.sample_ext()).collect();
    if r != proof.r {
        return false;
    }

    let mut claim = proof.c_val;
    let mut istar = Vec::with_capacity(d);
    for round in &proof.rounds {
        if round.eval(Ext::ZERO) + round.eval(Ext::ONE) != claim {
            return false;
        }
        for coeff in &round.0 {
            tr.observe_ext(*coeff);
        }
        let rj = tr.sample_ext();
        istar.push(rj);
        claim = round.eval(rj);
    }
    if istar != proof.istar {
        return false;
    }
    if claim != eq_partial(&r, &istar) * proof.a_val * proof.b_val {
        return false;
    }

    let target_ok = match proof.c {
        // The verifier knows the all-ones target, and the prover must agree.
        None => proof.c_val == Ext::ONE,
        Some(c) => claim_value_at_id(commitment, claims, c, &r) == Some(proof.c_val),
    };
    target_ok
        && claim_value_at_id(commitment, claims, a, &istar) == Some(proof.a_val)
        && claim_value_at_id(commitment, claims, b, &istar) == Some(proof.b_val)
}

/// Verify a [`MulSegmentProof`] whose target is the public all-ones vector.
pub fn verify_mul_ones(
    commitment: &CellSegmentCommitment,
    claims: &crate::gkr::segment::Claims<'_>,
    proof: &MulSegmentProof,
    tr: &mut Transcript,
) -> bool {
    proof.c.is_none() && verify_mul(commitment, claims, proof, tr)
}

/// `out[r][c] = src[idx[r]][c]`, over a flat cell with row stride `cols`.
///
/// This is how the MoE layer runs each expert only on the positions that selected it:
/// the expert's cells hold those rows and nothing else, and this claim ties them back
/// to `norm_moe`. One random weight per (row, column) turns the matrix equality into a
/// single inner-product identity; the source side scatters the weights into `idx`'s
/// rows, so only the gathered entries are touched.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GatherSegmentProof {
    pub out: usize,
    pub src: usize,
    /// Entries per row in both cells.
    pub cols: usize,
    /// The gathered rows, in the destination's row order.
    pub idx: Vec<usize>,
    pub b_out: Ext,
    pub c_out: LinearClaimProof,
    pub b_src: Ext,
    pub c_src: LinearClaimProof,
}

/// Claim that `out` is `src`'s rows `idx`, in order.
pub fn claim_gather(
    seg: &mut CellSegment,
    out: usize,
    src: usize,
    cols: usize,
    idx: &[usize],
    tr: &mut Transcript,
) -> GatherSegmentProof {
    // An expert that no position selected gathers zero rows: the claims are then
    // vacuous (both functionals are empty, so both values are zero).
    tr.observe_val(Fp::new(out as u64));
    tr.observe_val(Fp::new(src as u64));
    for &r in idx {
        tr.observe_val(Fp::new(r as u64));
    }
    let rows = idx.len();
    let n = rows * cols;
    let h = gather_functional(n, 1usize << seg.cells_meta(out).m(), tr);
    let scattered = scatter_rows(&h, cols, idx, 1usize << seg.cells_meta(src).m());

    let b_out = seg.claim_linear_id(out, 0, &h, tr);
    let b_src = seg.claim_linear_id(src, 0, &scattered, tr);
    GatherSegmentProof {
        out,
        src,
        cols,
        idx: idx.to_vec(),
        b_out: b_out.0,
        c_out: b_out.1,
        b_src: b_src.0,
        c_src: b_src.1,
    }
}

/// One random weight per entry of an `n`-entry row block, padded to the cell's arity.
fn gather_functional(n: usize, total: usize, tr: &mut Transcript) -> LinearH {
    LinearH::Blocks {
        coins: (0..n.max(2).next_power_of_two().trailing_zeros() as usize)
            .map(|_| tr.sample_val())
            .collect(),
        len: n,
        weights: vec![Fp::new(1)],
        total,
        offset: 0,
    }
}

/// `h`'s weights at its rows `idx`, read out into a cell whose rows are local.
///
/// The inverse direction of [`scatter_rows`]: used by the combine, where one expert's
/// cell holds its gathered rows *locally* (`j = 0..rows_e`) and each local row came from
/// position `idx[j]` of the output.
fn gather_rows(h: &LinearH, cols: usize, idx: &[usize], total: usize) -> LinearH {
    let dense = h.dense();
    let mut entries = Vec::with_capacity(idx.len() * cols);
    for (j, &row) in idx.iter().enumerate() {
        for c in 0..cols {
            entries.push((j * cols + c, dense[row * cols + c]));
        }
    }
    LinearH::Sparse { entries, len: total }
}

/// `h`'s weights placed at rows `idx` of a larger cell, entry `idx[r]·cols + c`.
fn scatter_rows(h: &LinearH, cols: usize, idx: &[usize], total: usize) -> LinearH {
    let dense = h.dense();
    let mut entries = Vec::with_capacity(idx.len() * cols);
    for (r, &row) in idx.iter().enumerate() {
        for c in 0..cols {
            entries.push((row * cols + c, dense[r * cols + c]));
        }
    }
    LinearH::Sparse { entries, len: total }
}

/// Verify a [`GatherSegmentProof`].
pub fn verify_gather(
    commitment: &CellSegmentCommitment,
    claims: &crate::gkr::segment::Claims<'_>,
    proof: &GatherSegmentProof,
    tr: &mut Transcript,
) -> bool {
    let (Some(m_out), Some(m_src)) = (
        commitment.cells.get(proof.out),
        commitment.cells.get(proof.src),
    ) else {
        return false;
    };
    let rows = proof.idx.len();
    if proof.cols == 0
        || rows > m_out.logical_rows
        || m_out.logical_cols != proof.cols
        || m_src.logical_cols != proof.cols
        || proof.idx.iter().any(|&r| r >= m_src.logical_rows)
    {
        return false;
    }
    tr.observe_val(Fp::new(proof.out as u64));
    tr.observe_val(Fp::new(proof.src as u64));
    for &r in &proof.idx {
        tr.observe_val(Fp::new(r as u64));
    }
    let n = rows * proof.cols;
    let h = gather_functional(n, 1usize << m_out.m(), tr);
    let scattered = scatter_rows(&h, proof.cols, &proof.idx, 1usize << m_src.m());

    let Some((z, cf)) = linear_verify(&proof.c_out, proof.b_out, tr) else {
        return false;
    };
    let Some(v) = claim_value_at_id(commitment, claims, proof.out, &z) else {
        return false;
    };
    if !linear_finish(&h, &z, cf, v) {
        return false;
    }
    let Some((z, cf)) = linear_verify(&proof.c_src, proof.b_src, tr) else {
        return false;
    };
    let Some(v) = claim_value_at_id(commitment, claims, proof.src, &z) else {
        return false;
    };
    linear_finish(&scattered, &z, cf, v) && proof.b_out == proof.b_src
}

/// `out = Σ_e rows idx_e of term_e`, scattered back into place.
///
/// The MoE combine: each expert contributed only the positions that selected it, and
/// this adds those contributions back at the right rows. One random weight per entry
/// of `out` gives one inner-product identity, so the verifier pays one claim for `out`
/// and one per expert over its *gathered* rows — `Σ_e rows_e = k·L` rows in total
/// instead of `64·L`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ScatterAddSegmentProof {
    pub out: usize,
    /// `(term cell, its row list)`, one per expert.
    pub terms: Vec<(usize, Vec<usize>)>,
    pub cols: usize,
    pub b_out: Ext,
    pub c_out: LinearClaimProof,
    /// One entry per expert, in the same order as `terms`.
    pub b_terms: Vec<(Ext, LinearClaimProof)>,
}

/// Claim the scattered sum.
/// One random-point linear claim value.
pub type LinPair = (Ext, LinearClaimProof);

/// Claim that a cell repeats one committed **per-row** value across its columns:
/// `bcast[r][c] == src[r]` for every `c`.
///
/// The scalar-multiply a softmax needs is `w[r][e] = e[r][e] · y[r]`, and a `mul` claim
/// wants two cells of equal shape — so the reciprocal is broadcast first. Both sides are
/// linear with public coins once the row's coins are summed, exactly like
/// [`WeightBroadcastProof`].
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RowBroadcastProof {
    pub bcast: usize,
    pub src: usize,
    pub rows: usize,
    pub cols: usize,
    pub r: Vec<Fp>,
    pub b_bcast: LinPair,
    pub b_src: LinPair,
}

/// [`RowBroadcastProof`]'s prover half.
pub fn claim_row_broadcast(
    seg: &mut CellSegment,
    bcast: usize,
    src: usize,
    rows: usize,
    cols: usize,
    tr: &mut Transcript,
) -> RowBroadcastProof {
    tr.observe_val(Fp::new(bcast as u64));
    tr.observe_val(Fp::new(src as u64));
    let m_b = seg.cells_meta(bcast).m();
    let (r, coins) = crate::pcs::linear_claim::sample_coins(1usize << m_b, tr);
    let b_bcast = seg.claim_linear_id(bcast, 0, &LinearH::Dense(r.clone()), tr);

    let entries: Vec<(usize, Fp)> = (0..rows)
        .map(|row| {
            let mut acc = Fp::new(0);
            for c in 0..cols {
                acc += r[row * cols + c];
            }
            (row, acc)
        })
        .filter(|(_, v)| *v != Fp::new(0))
        .collect();
    let len = 1usize << seg.cells_meta(src).m();
    let b_src = seg.claim_linear_id(src, 0, &LinearH::Sparse { entries, len }, tr);

    RowBroadcastProof {
        bcast,
        src,
        rows,
        cols,
        r: coins,
        b_bcast,
        b_src,
    }
}

/// [`claim_row_broadcast`]'s verifier half.
pub fn verify_row_broadcast(
    commitment: &CellSegmentCommitment,
    claims: &Claims<'_>,
    proof: &RowBroadcastProof,
    tr: &mut Transcript,
) -> bool {
    tr.observe_val(Fp::new(proof.bcast as u64));
    tr.observe_val(Fp::new(proof.src as u64));
    let Some(meta) = commitment.cells.get(proof.bcast) else {
        return false;
    };
    let (r, coins) = crate::pcs::linear_claim::sample_coins(1usize << meta.m(), tr);
    if coins != proof.r {
        return false;
    }
    let Some((z, cf)) = linear_verify(&proof.b_bcast.1, proof.b_bcast.0, tr) else {
        return false;
    };
    let Some(v) = claim_value_at_id(commitment, claims, proof.bcast, &z) else {
        return false;
    };
    if !linear_finish(&LinearH::Dense(r.clone()), &z, cf, v) {
        return false;
    }
    let entries: Vec<(usize, Fp)> = (0..proof.rows)
        .map(|row| {
            let mut acc = Fp::new(0);
            for c in 0..proof.cols {
                acc += r[row * proof.cols + c];
            }
            (row, acc)
        })
        .filter(|(_, v)| *v != Fp::new(0))
        .collect();
    let len = 1usize << commitment.cells.get(proof.src).map(|c| c.m()).unwrap_or(0);
    let h = LinearH::Sparse { entries, len };
    let Some((z, cf)) = linear_verify(&proof.b_src.1, proof.b_src.0, tr) else {
        return false;
    };
    let Some(v) = claim_value_at_id(commitment, claims, proof.src, &z) else {
        return false;
    };
    let ok = linear_finish(&h, &z, cf, v);
    if std::env::var("FLASHPROVE_DBG").is_ok() && !(ok && proof.b_bcast.0 == proof.b_src.0) {
        eprintln!(
            "dbg row_bcast: finish {ok}, bcast {:?} vs src {:?}",
            proof.b_bcast.0, proof.b_src.0
        );
    }
    ok && proof.b_bcast.0 == proof.b_src.0
}

/// Claim that a **broadcast** cell repeats one committed weight per row.
///
/// `bcast[r][c] == weights[token_of_row(r)][expert]` for every column `c`. With random
/// coins over the whole broadcast cell both sides collapse to a *linear* functional: on
/// the broadcast cell the coins are used as given, and on the weights cell each token's
/// coins are the row's column sum. No product claim is needed — only the `mul` that
/// applies the weights to the expert's output.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WeightBroadcastProof {
    pub bcast: usize,
    pub weights: usize,
    pub expert: usize,
    /// The token each gathered row came from.
    pub idx: Vec<usize>,
    pub r: Vec<Fp>,
    pub b_bcast: LinPair,
    pub b_weights: LinPair,
}

/// [`WeightBroadcastProof`]'s prover half.
#[allow(clippy::too_many_arguments)]
pub fn claim_weight_broadcast(
    seg: &mut CellSegment,
    bcast: usize,
    weights: usize,
    expert: usize,
    experts: usize,
    idx: &[usize],
    cols: usize,
    tr: &mut Transcript,
) -> WeightBroadcastProof {
    tr.observe_val(Fp::new(bcast as u64));
    tr.observe_val(Fp::new(weights as u64));
    tr.observe_val(Fp::new(expert as u64));
    for &r in idx {
        tr.observe_val(Fp::new(r as u64));
    }
    let m_b = seg.cells_meta(bcast).m();
    let (r, coins) = crate::pcs::linear_claim::sample_coins(1usize << m_b, tr);
    let b_bcast = seg.claim_linear_id(bcast, 0, &LinearH::Dense(r.clone()), tr);

    // The weights side: each row's coins are the sum of that row's column coins.
    let mut per_row: Vec<Fp> = Vec::with_capacity(idx.len());
    for row in 0..idx.len() {
        let mut acc = Fp::new(0);
        for c in 0..cols {
            acc += r[row * cols + c];
        }
        per_row.push(acc);
    }
    let mut entries: Vec<(usize, Fp)> = idx
        .iter()
        .enumerate()
        .filter(|(_, &tok)| tok < usize::MAX)
        .map(|(row, &tok)| (tok * experts + expert, per_row[row]))
        .collect();
    entries.retain(|(_, v)| *v != Fp::new(0));
    let len = 1usize << seg.cells_meta(weights).m();
    let h_w = LinearH::Sparse { entries, len };
    let b_weights = seg.claim_linear_id(weights, 0, &h_w, tr);

    WeightBroadcastProof {
        bcast,
        weights,
        expert,
        idx: idx.to_vec(),
        r: coins,
        b_bcast,
        b_weights,
    }
}

/// [`claim_weight_broadcast`]'s verifier half.
#[allow(clippy::too_many_arguments)]
pub fn verify_weight_broadcast(
    commitment: &CellSegmentCommitment,
    claims: &Claims<'_>,
    proof: &WeightBroadcastProof,
    experts: usize,
    cols: usize,
    tr: &mut Transcript,
) -> bool {
    tr.observe_val(Fp::new(proof.bcast as u64));
    tr.observe_val(Fp::new(proof.weights as u64));
    tr.observe_val(Fp::new(proof.expert as u64));
    for &r in &proof.idx {
        tr.observe_val(Fp::new(r as u64));
    }
    let dbg = std::env::var("FLASHPROVE_DBG").is_ok();
    let Some(meta) = commitment.cells.get(proof.bcast) else {
        if dbg {
            eprintln!("dbg wbcast: no bcast cell {}", proof.bcast);
        }
        return false;
    };
    let m_b = meta.m();
    let (r, coins) = crate::pcs::linear_claim::sample_coins(1usize << m_b, tr);
    if coins != proof.r {
        if dbg {
            eprintln!("dbg wbcast: coins differ (m {m_b})");
        }
        return false;
    }

    let Some((z, cf)) = linear_verify(&proof.b_bcast.1, proof.b_bcast.0, tr) else {
        if dbg {
            eprintln!("dbg wbcast: bcast linear_verify failed");
        }
        return false;
    };
    let Some(v) = claim_value_at_id(commitment, claims, proof.bcast, &z) else {
        if dbg {
            eprintln!("dbg wbcast: no claim at bcast {}", proof.bcast);
        }
        return false;
    };
    if !linear_finish(&LinearH::Dense(r.clone()), &z, cf, v) {
        if dbg {
            eprintln!("dbg wbcast: bcast finish failed");
        }
        return false;
    }

    let mut entries: Vec<(usize, Fp)> = proof
        .idx
        .iter()
        .enumerate()
        .map(|(row, tok)| {
            let mut acc = Fp::new(0);
            for c in 0..cols {
                acc += r[row * cols + c];
            }
            (tok * experts + proof.expert, acc)
        })
        .collect();
    entries.retain(|(_, v)| *v != Fp::new(0));
    let len = 1usize << commitment.cells.get(proof.weights).map(|c| c.m()).unwrap_or(0);
    let h_w = LinearH::Sparse { entries, len };
    let Some((z, cf)) = linear_verify(&proof.b_weights.1, proof.b_weights.0, tr) else {
        if dbg {
            eprintln!("dbg wbcast: weights linear_verify failed");
        }
        return false;
    };
    let Some(v) = claim_value_at_id(commitment, claims, proof.weights, &z) else {
        if dbg {
            eprintln!("dbg wbcast: no claim at weights {}", proof.weights);
        }
        return false;
    };
    if !linear_finish(&h_w, &z, cf, v) {
        if dbg {
            eprintln!("dbg wbcast: weights finish failed");
        }
        return false;
    }
    let ok = proof.b_bcast.0 == proof.b_weights.0;
    if std::env::var("FLASHPROVE_DBG").is_ok() && !ok {
        eprintln!(
            "dbg w_bcast: bcast {:?} vs weights {:?}",
            proof.b_bcast.0, proof.b_weights.0
        );
    }
    ok
}

pub fn claim_scatter_add(
    seg: &mut CellSegment,
    out: usize,
    terms: &[(usize, Vec<usize>)],
    cols: usize,
    tr: &mut Transcript,
) -> ScatterAddSegmentProof {
    tr.observe_val(Fp::new(out as u64));
    for (t, idx) in terms {
        tr.observe_val(Fp::new(*t as u64));
        for &r in idx {
            tr.observe_val(Fp::new(r as u64));
        }
    }
    let rows = 1usize << seg.cells_meta(out).m();
    let n = seg.cells_meta(out).logical_rows * cols;
    let f = gather_functional(n, rows, tr);
    let b_out = seg.claim_linear_id(out, 0, &f, tr);
    let mut b_terms = Vec::with_capacity(terms.len());
    for (t, idx) in terms {
        let gathered = gather_rows(&f, cols, idx, 1usize << seg.cells_meta(*t).m());
        let b = seg.claim_linear_id(*t, 0, &gathered, tr);
        b_terms.push((b.0, b.1));
    }
    ScatterAddSegmentProof {
        out,
        terms: terms.to_vec(),
        cols,
        b_out: b_out.0,
        c_out: b_out.1,
        b_terms,
    }
}

/// Verify a [`ScatterAddSegmentProof`].
pub fn verify_scatter_add(
    commitment: &CellSegmentCommitment,
    claims: &crate::gkr::segment::Claims<'_>,
    proof: &ScatterAddSegmentProof,
    tr: &mut Transcript,
) -> bool {
    let Some(m_out) = commitment.cells.get(proof.out) else {
        return false;
    };
    if proof.cols == 0
        || m_out.logical_cols != proof.cols
        || proof.terms.len() != proof.b_terms.len()
    {
        return false;
    }
    for (t, idx) in &proof.terms {
        let Some(m) = commitment.cells.get(*t) else {
            return false;
        };
        if m.logical_cols != proof.cols
            || idx.len() > m.logical_rows
            || idx.iter().any(|&r| r >= m_out.logical_rows)
        {
            return false;
        }
    }
    tr.observe_val(Fp::new(proof.out as u64));
    for (t, idx) in &proof.terms {
        tr.observe_val(Fp::new(*t as u64));
        for &r in idx {
            tr.observe_val(Fp::new(r as u64));
        }
    }
    let rows = 1usize << m_out.m();
    let f = gather_functional(m_out.logical_rows * proof.cols, rows, tr);
    let Some((z, cf)) = linear_verify(&proof.c_out, proof.b_out, tr) else {
        return false;
    };
    let Some(v) = claim_value_at_id(commitment, claims, proof.out, &z) else {
        return false;
    };
    if !linear_finish(&f, &z, cf, v) {
        return false;
    }
    let mut sum = Ext::ZERO;
    for ((t, idx), (b, c)) in proof.terms.iter().zip(&proof.b_terms) {
        let Some(m) = commitment.cells.get(*t) else {
            return false;
        };
        let gathered = gather_rows(&f, proof.cols, idx, 1usize << m.m());
        let Some((z, cf)) = linear_verify(c, *b, tr) else {
            return false;
        };
        let Some(v) = claim_value_at_id(commitment, claims, *t, &z) else {
            return false;
        };
        if !linear_finish(&gathered, &z, cf, v) {
            return false;
        }
        sum += *b;
    }
    proof.b_out == sum
}

    /// The rows a gathered expert cell was built from, bound to the committed `choice`.
    ///
    /// The list is public (an expert's row set is not secret), so the verifier checks it
    /// directly: it must be **strictly increasing** (hence distinct and ordered) and it
    /// must be exactly the positions where `choice[p][expert] = 1`. Two linear claims
    /// settle the latter — every listed row is selected, and the list is as long as the
    /// selected set — which together with distinctness give set equality. `choice` is
    /// stored flat, with row stride `experts`.
    #[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
    pub struct SelectionSegmentProof {
        pub choice: usize,
        pub rows: usize,
        pub experts: usize,
        /// The expert column this list belongs to.
        pub expert: usize,
        /// The gathered rows, strictly increasing.
        pub idx: Vec<usize>,
        /// `Σ_{r∈idx} choice[r][expert]`, which must equal `idx.len()`.
        pub b_rows: Ext,
        pub c_rows: LinearClaimProof,
        /// `Σ_p choice[p][expert]`, likewise.
        pub b_total: Ext,
        pub c_total: LinearClaimProof,
    }

    /// The flat indices of one expert column.
    fn column_indices(
        rows: usize,
        experts: usize,
        expert: usize,
    ) -> impl Iterator<Item = usize> {
        (0..rows).map(move |p| p * experts + expert)
    }

    /// Claim that `idx` lists exactly the rows whose `choice[·][expert]` is one.
    pub fn claim_selection(
        seg: &mut CellSegment,
        choice: usize,
        rows: usize,
        experts: usize,
        expert: usize,
        idx: &[usize],
        tr: &mut Transcript,
    ) -> SelectionSegmentProof {
        assert!(
            idx.windows(2).all(|w| w[0] < w[1]),
            "a selection must be strictly increasing"
        );
        tr.observe_val(Fp::new(choice as u64));
        tr.observe_val(Fp::new(expert as u64));
        for &r in idx {
            tr.observe_val(Fp::new(r as u64));
        }
        let n = 1usize << seg.cells_meta(choice).m();
        let listed = LinearH::Sparse {
            entries: idx
                .iter()
                .map(|&r| (r * experts + expert, Fp::new(1)))
                .collect(),
            len: n,
        };
        let column = LinearH::Sparse {
            entries: column_indices(rows, experts, expert)
                .map(|i| (i, Fp::new(1)))
                .collect(),
            len: n,
        };
        let b_rows = seg.claim_linear_id(choice, 0, &listed, tr);
        let b_total = seg.claim_linear_id(choice, 0, &column, tr);
        SelectionSegmentProof {
            choice,
            rows,
            experts,
            expert,
            idx: idx.to_vec(),
            b_rows: b_rows.0,
            c_rows: b_rows.1,
            b_total: b_total.0,
            c_total: b_total.1,
        }
    }

    /// Verify a [`SelectionSegmentProof`].
    pub fn verify_selection(
        commitment: &CellSegmentCommitment,
        claims: &crate::gkr::segment::Claims<'_>,
        proof: &SelectionSegmentProof,
        tr: &mut Transcript,
    ) -> bool {
        let Some(meta) = commitment.cells.get(proof.choice) else {
            return false;
        };
        let n = 1usize << meta.m();
        let want = Ext::from(Fp::new(proof.idx.len() as u64));
        if proof.experts == 0
            || proof.expert >= proof.experts
            || meta.logical_rows != proof.rows
            || meta.logical_cols != proof.experts
            || proof.idx.iter().any(|&r| r >= proof.rows)
            || !proof.idx.windows(2).all(|w| w[0] < w[1])
        {
            return false;
        }
        tr.observe_val(Fp::new(proof.choice as u64));
        tr.observe_val(Fp::new(proof.expert as u64));
        for &r in &proof.idx {
            tr.observe_val(Fp::new(r as u64));
        }
        let listed = LinearH::Sparse {
            entries: proof
                .idx
                .iter()
                .map(|&r| (r * proof.experts + proof.expert, Fp::new(1)))
                .collect(),
            len: n,
        };
        let column = LinearH::Sparse {
            entries: column_indices(proof.rows, proof.experts, proof.expert)
                .map(|i| (i, Fp::new(1)))
                .collect(),
            len: n,
        };
        let Some((z, cf)) = linear_verify(&proof.c_rows, proof.b_rows, tr) else {
            return false;
        };
        let Some(v) = claim_value_at_id(commitment, claims, proof.choice, &z) else {
            return false;
        };
        if !linear_finish(&listed, &z, cf, v) {
            return false;
        }
        let Some((z, cf)) = linear_verify(&proof.c_total, proof.b_total, tr) else {
            return false;
        };
        let Some(v) = claim_value_at_id(commitment, claims, proof.choice, &z) else {
            return false;
        };
        if !linear_finish(&column, &z, cf, v) {
            return false;
        }
        proof.b_rows == want && proof.b_total == want
    }
/// A reshape claim: the flat element multiset is unchanged, so the same `r`
/// linear functional must give the same value on both cells.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ReshapeSegmentProof {
    pub input: usize,
    pub output: usize,
    pub b_in: Ext,
    pub c_in: LinearClaimProof,
    pub b_out: Ext,
    pub c_out: LinearClaimProof,
}

/// Claim that `output` is `input` re-interpreted with a different shape.
pub fn claim_reshape(
    seg: &mut CellSegment,
    input: usize,
    output: usize,
    tr: &mut Transcript,
) -> ReshapeSegmentProof {
    let n = 1usize << seg.cells[output].m();
    tr.observe_val(Fp::new(input as u64));
    tr.observe_val(Fp::new(output as u64));
    let h = crate::pcs::linear_claim::sample(n, tr);
    let (b_in, c_in) = seg.claim_linear_id(input, 0, &h, tr);
    let (b_out, c_out) = seg.claim_linear_id(output, 0, &h, tr);
    ReshapeSegmentProof {
        input,
        output,
        b_in,
        c_in,
        b_out,
        c_out,
    }
}

/// Verify a [`ReshapeSegmentProof`].
pub fn verify_reshape(
    commitment: &CellSegmentCommitment,
    claims: &crate::gkr::segment::Claims<'_>,
    proof: &ReshapeSegmentProof,
    tr: &mut Transcript,
) -> bool {
    let Some(meta) = commitment.cells.get(proof.output) else {
        return false;
    };
    if commitment.cells.get(proof.input).is_none() {
        return false;
    }
    let n = 1usize << meta.m();
    tr.observe_val(Fp::new(proof.input as u64));
    tr.observe_val(Fp::new(proof.output as u64));
    let h = crate::pcs::linear_claim::sample(n, tr);

    let Some((z_in, c_in)) = linear_verify(&proof.c_in, proof.b_in, tr) else {
        return false;
    };
    let Some(v_in) = claim_value_at_id(commitment, claims, proof.input, &z_in) else {
        return false;
    };
    let Some((z_out, c_out)) = linear_verify(&proof.c_out, proof.b_out, tr) else {
        return false;
    };
    let Some(v_out) = claim_value_at_id(commitment, claims, proof.output, &z_out) else {
        return false;
    };
    linear_finish(&h, &z_in, c_in, v_in)
        && linear_finish(&h, &z_out, c_out, v_out)
        && proof.b_in == proof.b_out
}

/// One row of a weighted sum: `out[s] = Σ_t choice[s][t] · term_t[s]`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WeightedSumRowProof {
    pub out: usize,
    pub choice: usize,
    pub s: usize,
    pub hidden: usize,
    pub experts: usize,
    pub b_out: Ext,
    pub c_out: LinearClaimProof,
    /// `(term cell, ⟨r, term row⟩, sumcheck)`, in term order.
    pub terms: Vec<(usize, Ext, LinearClaimProof)>,
    pub b_choice: Ext,
    pub c_choice: LinearClaimProof,
}

/// Claim one row of `out = choice · terms` (a mixture-of-experts combine).
///
/// `r` is sampled per row, then:
/// * `b_out = ⟨r, out[s]⟩` — one `Block` claim on the `out` cell,
/// * `b_t = ⟨r, term_t[s]⟩` — one `Block` claim per term cell,
/// * `b_choice = Σ_t b_t · choice[s][t]` — one `Block` claim on the choice cell.
///
/// No row is materialised or committed: every row is a slice of a cell that the
/// segment already holds.
pub fn claim_weighted_sum(
    seg: &mut CellSegment,
    out: usize,
    terms: &[usize],
    choice: usize,
    s: usize,
    hidden: usize,
    experts: usize,
    tr: &mut Transcript,
) -> WeightedSumRowProof {
    tr.observe_val(Fp::new(out as u64));
    for &t in terms {
        tr.observe_val(Fp::new(t as u64));
    }
    tr.observe_val(Fp::new(choice as u64));
    tr.observe_val(Fp::new(s as u64));

    let row_coins = crate::pcs::linear_claim::sample(hidden, tr).coins().to_vec();
    // The row is the equality tensor placed at the row's offset inside the cell, so
    // the verifier evaluates it from `log2(hidden)` coins instead of folding a
    // `hidden`-long vector — one claim per (row, expert) adds up fast.
    let row = |len: usize| LinearH::Blocks {
        coins: row_coins.clone(),
        len: hidden,
        weights: vec![Fp::new(1)],
        total: len,
        offset: s * hidden,
    };

    let out_len = 1usize << seg.cells[out].m();
    let (b_out, c_out) = seg.claim_linear_id(out, 0, &row(out_len), tr);
    let mut tvals = Vec::with_capacity(terms.len());
    let mut proofs = Vec::with_capacity(terms.len());
    for &t in terms {
        let len = 1usize << seg.cells[t].m();
        let (b, c) = seg.claim_linear_id(t, 0, &row(len), tr);
        tvals.push(b);
        proofs.push((t, b, c));
    }

    let h_choice = LinearH::Block {
        start: s * experts,
        values: tvals
            .iter()
            .map(|&b| ext_to_fp(b).expect("claim value is in the base field"))
            .collect(),
        len: 1usize << seg.cells[choice].m(),
    };
    let (b_choice, c_choice) = seg.claim_linear_id(choice, 0, &h_choice, tr);

    WeightedSumRowProof {
        out,
        choice,
        s,
        hidden,
        experts,
        b_out,
        c_out,
        terms: proofs,
        b_choice,
        c_choice,
    }
}

/// Verify one row of a weighted sum.
pub fn verify_weighted_sum(
    commitment: &CellSegmentCommitment,
    claims: &crate::gkr::segment::Claims<'_>,
    proof: &WeightedSumRowProof,
    tr: &mut Transcript,
) -> bool {
    if commitment.cells.get(proof.out).is_none()
        || commitment.cells.get(proof.choice).is_none()
        || proof.terms.len() != proof.experts
        || proof
            .terms
            .iter()
            .any(|(t, _, _)| commitment.cells.get(*t).is_none())
    {
        return false;
    }

    tr.observe_val(Fp::new(proof.out as u64));
    for (t, _, _) in &proof.terms {
        tr.observe_val(Fp::new(*t as u64));
    }
    tr.observe_val(Fp::new(proof.choice as u64));
    tr.observe_val(Fp::new(proof.s as u64));

    let row_coins = crate::pcs::linear_claim::sample(proof.hidden, tr)
        .coins()
        .to_vec();
    let row = |cell: usize| LinearH::Blocks {
        coins: row_coins.clone(),
        len: proof.hidden,
        weights: vec![Fp::new(1)],
        total: 1usize << commitment.cells[cell].m(),
        offset: proof.s * proof.hidden,
    };

    let Some((z, cf)) = linear_verify(&proof.c_out, proof.b_out, tr) else {
        return false;
    };
    let Some(v) = claim_value_at_id(commitment, claims, proof.out, &z) else {
        return false;
    };
    if !linear_finish(&row(proof.out), &z, cf, v) {
        return false;
    }

    let mut tvals = Vec::with_capacity(proof.terms.len());
    for (t, b, c) in &proof.terms {
        let Some((z, cf)) = linear_verify(c, *b, tr) else {
            return false;
        };
        let Some(v) = claim_value_at_id(commitment, claims, *t, &z) else {
            return false;
        };
        if !linear_finish(&row(*t), &z, cf, v) {
            return false;
        }
        // A verified claim is a base-field product, so the high coefficients are 0.
        let Some(x) = ext_to_fp(*b) else {
            return false;
        };
        tvals.push(x);
    }

    let h_choice = LinearH::Block {
        start: proof.s * proof.experts,
        values: tvals,
        len: 1usize << commitment.cells[proof.choice].m(),
    };
    let Some((z, cf)) = linear_verify(&proof.c_choice, proof.b_choice, tr) else {
        return false;
    };
    let Some(v) = claim_value_at_id(commitment, claims, proof.choice, &z) else {
        return false;
    };
    linear_finish(&h_choice, &z, cf, v) && proof.b_out == proof.b_choice
}

/// A field element known to lie in the base field (a sumcheck claim value).
fn ext_to_fp(e: Ext) -> Option<Fp> {
    use p3_field::BasedVectorSpace;
    let c = <Ext as BasedVectorSpace<Fp>>::as_basis_coefficients_slice(&e);
    if c[1..].iter().any(|&x| x != Fp::ZERO) {
        return None;
    }
    Some(c[0])
}

/// Where a logical operand lives inside a committed cell.
///
/// Every op works on a *view* of a cell: the whole cell, a contiguous block, or a
/// gather that fixes some index bits and permutes the rest (the attention head
/// layout). Because all extents are powers of two these are **bit maps** on the
/// cell index, so a view's evaluation is a point evaluation of the whole cell at
/// a point whose extra coordinates are Boolean — no separate commitment and no
/// linear claim.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum View {
    /// The whole cell.
    Whole,
    /// Logical bit `k` reads cell bit `map[k]`; every other cell bit is fixed.
    Mapped {
        map: Vec<usize>,
        fixed: Vec<(usize, bool)>,
    },
}

impl View {
    /// A contiguous block of `bits` low bits starting at `start`.
    ///
    /// # Panics
    ///
    /// `start` must be a multiple of `2^bits`.
    pub fn block(m: usize, start: usize, bits: usize) -> Self {
        assert!(bits <= m, "block wider than the cell");
        assert_eq!(start & ((1 << bits) - 1), 0, "block must be aligned");
        let high = start >> bits;
        let fixed = (0..m - bits)
            .map(|i| (bits + i, (high >> i) & 1 == 1))
            .collect();
        Self::Mapped {
            map: (0..bits).collect(),
            fixed,
        }
    }

    /// A gather: logical bit `k` reads cell bit `map[k]`, the rest are fixed.
    pub fn gather(map: Vec<usize>, fixed: Vec<(usize, bool)>) -> Self {
        Self::Mapped { map, fixed }
    }

    /// Swap the low `lo` bits with the high `hi` bits of an `lo + hi`-bit cell.
    ///
    /// This is the transpose of a row-major matrix whose row and column counts are
    /// both powers of two: logical `[hi][lo]` reads cell `[lo][hi]`.
    ///
    /// # Panics
    ///
    /// `lo + hi` must equal the cell's arity.
    pub fn swap_blocks(lo: usize, hi: usize) -> Self {
        let map = (0..lo + hi)
            .map(|k| if k < lo { hi + k } else { k - lo })
            .collect();
        Self::Mapped {
            map,
            fixed: Vec::new(),
        }
    }

    /// Bits of the logical view.
    pub fn bits(&self, m: usize) -> usize {
        match self {
            Self::Whole => m,
            Self::Mapped { map, .. } => map.len(),
        }
    }

    /// The logical values this view exposes from a cell of arity `m`.
    pub fn values(&self, cell: &[Fp], m: usize) -> Vec<Fp> {
        match self {
            Self::Whole => {
                assert_eq!(cell.len(), 1 << m);
                cell.to_vec()
            }
            Self::Mapped { map, fixed } => {
                self.assert_covers(m);
                let bits = map.len();
                (0..(1usize << bits))
                    .map(|logical| {
                        let mut idx = 0usize;
                        for (k, &b) in map.iter().enumerate() {
                            if (logical >> k) & 1 == 1 {
                                idx |= 1 << b;
                            }
                        }
                        for &(b, v) in fixed {
                            if v {
                                idx |= 1 << b;
                            }
                        }
                        cell[idx]
                    })
                    .collect()
            }
        }
    }

    /// The cell point at which this view equals `logical`.
    pub fn point(&self, logical: &[Ext], m: usize) -> Vec<Ext> {
        match self {
            Self::Whole => {
                assert_eq!(logical.len(), m, "whole view arity");
                logical.to_vec()
            }
            Self::Mapped { map, fixed } => {
                self.assert_covers(m);
                assert_eq!(logical.len(), map.len(), "view arity");
                let mut out = vec![Ext::ZERO; m];
                for (k, &b) in map.iter().enumerate() {
                    out[b] = logical[k];
                }
                for &(b, v) in fixed {
                    out[b] = if v { Ext::ONE } else { Ext::ZERO };
                }
                out
            }
        }
    }

    fn assert_covers(&self, m: usize) {
        if let Self::Mapped { map, fixed } = self {
            let mut seen = vec![false; m];
            for &b in map.iter().chain(fixed.iter().map(|(b, _)| b)) {
                assert!(b < m, "view bit outside the cell");
                assert!(!seen[b], "view bit covered twice");
                seen[b] = true;
            }
            assert!(seen.iter().all(|&s| s), "view must cover every cell bit");
        }
    }
}

/// A `C = A·B` claim over three flat committed cells.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MatmulSegmentProof {
    pub ln: usize,
    pub lm: usize,
    pub lp: usize,
    pub rounds: Vec<RoundPoly>,
    pub a_val: Ext,
    pub b_val: Ext,
    pub c_val: Ext,
}

/// Claim `C = A·B` for `A: 2^ln × 2^lm`, `B: 2^lm × 2^lp`, `C: 2^ln × 2^lp`,
/// all row-major flat cells of `seg`.
///
/// This is the segment port of [`crate::gkr::protocol::prove_gkr_matmul`]: the
/// sumcheck is unchanged, but the three surviving evaluations are plain cell
/// openings instead of three `InnerProductProof`s each with their own `p`/`q`
/// commitments.
pub fn claim_matmul(
    seg: &mut CellSegment,
    cells: (usize, usize, usize),
    views: (&View, &View, &View),
    tr: &mut Transcript,
    (ln, lm, lp): (usize, usize, usize),
) -> MatmulSegmentProof {
    let (ca, cb, cc) = cells;
    for id in [ca, cb, cc] {
        tr.observe_val(Fp::new(id as u64));
    }
    let r: Vec<Ext> = (0..ln).map(|_| tr.sample_ext()).collect();
    let s: Vec<Ext> = (0..lp).map(|_| tr.sample_ext()).collect();

    let (m_a, m_b, m_c) = (
        seg.cells_meta(ca).m(),
        seg.cells_meta(cb).m(),
        seg.cells_meta(cc).m(),
    );
    let to_ext = |v: Vec<Fp>| -> Vec<Ext> { v.into_iter().map(Ext::from).collect() };
    let a = to_ext(views.0.values(&seg.values(ca, 0), m_a));
    let b = to_ext(views.1.values(&seg.values(cb, 0), m_b));
    let c = to_ext(views.2.values(&seg.values(cc, 0), m_c));
    assert_eq!(a.len(), 1 << (ln + lm), "A dimensions");
    assert_eq!(b.len(), 1 << (lm + lp), "B dimensions");
    assert_eq!(c.len(), 1 << (ln + lp), "C dimensions");

    let c_val = matrix_mle(&c, &r, &s);
    drop(c);

    // Contraction MLEs, each a single pass over the operand:
    //   p[k] = Ã(r, k) = Σ_n eq(r, n)·a[n·2^lm + k]
    //   q[k] = B̃(k, s) = Σ_t eq(s, t)·b[k·2^lp + t]
    // The `2^lm`-fold `matrix_mle` sweep this replaces is `O(N·K·K)`.
    let mut p = vec![Ext::ZERO; 1 << lm];
    for (n, rn) in (0..(1usize << ln))
        .map(|n| (n, crate::field::eq(&r, n)))
        .filter(|&(_, rn)| rn != Ext::ZERO)
    {
        let base = n << lm;
        for k in 0..(1 << lm) {
            p[k] += rn * a[base + k];
        }
    }
    drop(a);

    let eq_s: Vec<Ext> = (0..(1usize << lp))
        .map(|t| crate::field::eq(&s, t))
        .collect();
    let mut q = vec![Ext::ZERO; 1 << lm];
    for (k, qk) in q.iter_mut().enumerate() {
        let base = k << lp;
        for (t, &et) in eq_s.iter().enumerate() {
            *qk += et * b[base + t];
        }
    }
    drop(b);

    let mut kstar = Vec::with_capacity(lm);
    let mut rounds = Vec::with_capacity(lm);
    for i in 0..lm {
        let round = round_poly_product(&p, &q, lm, i, &kstar);
        for coeff in &round.0 {
            tr.observe_ext(*coeff);
        }
        let ri = tr.sample_ext();
        rounds.push(round);
        kstar.push(ri);
    }

    let a_val = mle_eval(&p, &kstar);
    let b_val = mle_eval(&q, &kstar);

    // The three surviving evaluations are now ordinary cell openings, at the
    // points the views translate to.
    let opened_a = seg.claim_id_view(ca, views.0, &concat(&kstar, &r))[0];
    let opened_b = seg.claim_id_view(cb, views.1, &concat(&s, &kstar))[0];
    let opened_c = seg.claim_id_view(cc, views.2, &concat(&s, &r))[0];
    assert_eq!(opened_a, a_val, "A opening matches the sumcheck");
    assert_eq!(opened_b, b_val, "B opening matches the sumcheck");
    assert_eq!(opened_c, c_val, "C opening matches the sumcheck");

    MatmulSegmentProof {
        ln,
        lm,
        lp,
        rounds,
        a_val,
        b_val,
        c_val,
    }
}

/// Verify a [`MatmulSegmentProof`] against the segment's recorded openings.
pub fn verify_matmul(
    commitment: &CellSegmentCommitment,
    claims: &crate::gkr::segment::Claims<'_>,
    cells: (usize, usize, usize),
    views: (&View, &View, &View),
    proof: &MatmulSegmentProof,
    tr: &mut Transcript,
) -> bool {
    let (ca, cb, cc) = cells;
    let (Some(ma), Some(mb), Some(mc)) = (
        commitment.cells.get(ca).map(|c| c.m()),
        commitment.cells.get(cb).map(|c| c.m()),
        commitment.cells.get(cc).map(|c| c.m()),
    ) else {
        return false;
    };
    for id in [ca, cb, cc] {
        tr.observe_val(Fp::new(id as u64));
    }
    let (ln, lm, lp) = (proof.ln, proof.lm, proof.lp);
    let r: Vec<Ext> = (0..ln).map(|_| tr.sample_ext()).collect();
    let s: Vec<Ext> = (0..lp).map(|_| tr.sample_ext()).collect();
    if proof.rounds.len() != lm
        || views.0.bits(ma) != ln + lm
        || views.1.bits(mb) != lm + lp
        || views.2.bits(mc) != ln + lp
    {
        return false;
    }

    let mut claim = proof.c_val;
    let mut kstar = Vec::with_capacity(lm);
    for round in &proof.rounds {
        if round.eval(Ext::ZERO) + round.eval(Ext::ONE) != claim {
            return false;
        }
        for coeff in &round.0 {
            tr.observe_ext(*coeff);
        }
        let ri = tr.sample_ext();
        kstar.push(ri);
        claim = round.eval(ri);
    }
    if claim != proof.a_val * proof.b_val {
        return false;
    }

    claim_value_at_id(
        commitment,
        claims,
        ca,
        &views.0.point(&concat(&kstar, &r), ma),
    ) == Some(proof.a_val)
        && claim_value_at_id(
            commitment,
            claims,
            cb,
            &views.1.point(&concat(&s, &kstar), mb),
        ) == Some(proof.b_val)
        && claim_value_at_id(commitment, claims, cc, &views.2.point(&concat(&s, &r), mc))
            == Some(proof.c_val)
}

/// Verify a cell segment against `claims` (in the prover's record order).
pub fn verify(
    commitment: &CellSegmentCommitment,
    claims: &crate::gkr::segment::Claims<'_>,
    proof: &whir_stacked::Proof,
    ch: &mut Challenger,
) -> bool {
    // Cell id + column count must agree with the commitment before any PCS work.
    if claims.is_empty()
        || claims.iter().any(|c| {
            c.cols.len() != c.values.len()
                || commitment
                    .cells
                    .get(c.cell)
                    .is_none_or(|meta| c.cols.iter().any(|&k| k >= meta.cols))
        })
    {
        return false;
    }
    let (table_of, col_of) = packing(&commitment.cells);
    let flat: Vec<whir_stacked::Claim> = claims
        .iter()
        .map(|c| {
            let base = col_of[c.cell];
            whir_stacked::Claim {
                table: table_of[c.cell],
                cols: c.cols.iter().map(|&k| base + k).collect(),
                point: c.point.clone(),
                values: c.values.clone(),
            }
        })
        .collect();
    whir_stacked::verify(&commitment.pcs, &flat, proof, ch)
}

/// Look up the **first** claim on the cell named `name` (verifier side convenience).
pub fn claim_of<'a>(
    commitment: &CellSegmentCommitment,
    claims: &'a [CellClaim],
    name: &str,
) -> Option<&'a CellClaim> {
    let id = commitment.cell(name)?;
    claims.iter().find(|c| c.cell == id)
}

/// Values of every named cell claim, keyed by name; the **last** claim on a cell wins.
pub fn values_by_name<'a>(
    commitment: &'a CellSegmentCommitment,
    claims: &crate::gkr::segment::Claims<'_>,
) -> HashMap<&'a str, Vec<Ext>> {
    claims
        .iter()
        .filter_map(|c| {
            commitment
                .cells
                .get(c.cell)
                .map(|m| (m.name.as_str(), c.values.clone()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use crate::gkr::segment::Claims;
    use super::*;
    use crate::pcs::transcript::new_challenger;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    fn rand_point(rng: &mut StdRng, m: usize) -> Vec<Ext> {
        (0..m)
            .map(|_| Ext::from(Fp::new(rng.random::<u64>() % 0xFFFF_FFFF_0000_0001)))
            .collect()
    }

    fn cell(name: &str, rows: usize, cols: usize, rng: &mut StdRng) -> Cell {
        let values = (0..rows * cols)
            .map(|_| rng.random::<i64>() % 97 - 48)
            .collect();
        Cell::new(name, rows, cols, values)
    }

    #[test]
    fn non_power_of_two_rows_and_cols() {
        // 6 rows pads to 8; 3 columns open as one batch.
        let mut rng = StdRng::seed_from_u64(1);
        let a = cell("a", 6, 3, &mut rng);
        let b = cell("b", 8, 1, &mut rng);

        let mut seg = CellSegment::seal(&[a.clone(), b.clone()], Params::default());
        let ca = seg.commitment();
        assert_eq!(ca.cells[0].rows, 6);
        assert_eq!(ca.cells[0].m(), 3);

        let z = rand_point(&mut rng, 3);
        let va = seg.claim("a", &z);
        assert_eq!(va.len(), 3);
        let vb = seg.claim("b", &rand_point(&mut rng, 3));
        assert_eq!(vb.len(), 1);

        // The claimed values really are the column MLEs (computed independently).
        for j in 0..3 {
            let col: Vec<Fp> = (0..8)
                .map(|i| {
                    if i < 6 {
                        signed(a.values[i * 3 + j])
                    } else {
                        Fp::ZERO
                    }
                })
                .collect();
            let expect = crate::field::sumcheck::mle_value(&col, &z);
            assert_eq!(va[j], expect);
        }

        let claims = seg.claims().to_vec();
        let proof = seg.prove(&mut new_challenger());
        let mut vch = new_challenger();
        assert!(verify(&ca, &Claims::new(&claims), &proof, &mut vch));

        // Flipping one column value is rejected.
        let mut bad = claims.clone();
        bad[0].values[1] += Ext::ONE;
        let mut vch = new_challenger();
        assert!(!verify(&ca, &Claims::new(&bad), &proof, &mut vch));

        // A column-count mismatch fails closed (no panic).
        let mut bad = claims.clone();
        bad[1].values.push(Ext::ONE);
        let mut vch = new_challenger();
        assert!(!verify(&ca, &Claims::new(&bad), &proof, &mut vch));
    }

    #[test]
    fn subset_of_columns() {
        let mut rng = StdRng::seed_from_u64(2);
        let a = cell("a", 8, 4, &mut rng);
        let mut seg = CellSegment::seal(&[a.clone()], Params::default());
        let ca = seg.commitment();

        let z = rand_point(&mut rng, 3);
        let v = seg.claim_cols("a", &[1, 3], &z);
        assert_eq!(v.len(), 2);

        let full = seg.claim("a", &z);
        assert_eq!(v, vec![full[1], full[3]]);

        let claims = seg.claims().to_vec();
        let proof = seg.prove(&mut new_challenger());
        let mut vch = new_challenger();
        assert!(verify(&ca, &Claims::new(&claims), &proof, &mut vch));
        assert_eq!(claim_of(&ca, &Claims::new(&claims), "a").unwrap().values.len(), 2);
        assert_eq!(claims[1].values.len(), 4);
        assert_eq!(values_by_name(&ca, &Claims::new(&claims))["a"].len(), 4);
    }

    #[test]
    fn weight_tensor_commitment_is_deterministic() {
        let mut rng = StdRng::seed_from_u64(4);
        let vals: Vec<i16> = (0..6 * 3).map(|_| rng.random::<i16>()).collect();
        let w = WeightMatrix::new("w", 6, 3, vals);

        // The commit phase and the prove phase must derive the same root.
        let c0 = CellSegment::seal_weight(&w, Params::default()).commitment();
        let c1 = CellSegment::seal_weight(&w, Params::default()).commitment();
        assert_eq!(c0.pcs.root, c1.pcs.root);
        assert_eq!(c0.cells[0], c1.cells[0]);

        let mut seg = CellSegment::seal_weight(&w, Params::default());
        let z = rand_point(&mut rng, 3);
        let v = seg.claim("w", &z);
        // Independent check: the MLE of the signed, row-padded columns.
        for j in 0..3 {
            let col: Vec<Fp> = (0..8)
                .map(|i| {
                    if i < 6 {
                        signed(w.values[i * 3 + j] as i64)
                    } else {
                        Fp::ZERO
                    }
                })
                .collect();
            assert_eq!(v[j], crate::field::sumcheck::mle_value(&col, &z));
        }

        let claims = seg.claims().to_vec();
        let proof = seg.prove(&mut new_challenger());
        let mut vch = new_challenger();
        assert!(verify(&c0, &Claims::new(&claims), &proof, &mut vch));
    }

    #[test]
    fn linear_claim_tie_row_to_full_cell() {
        // The `tie_row` shape: `row` is `full[start..start + d]`.
        use crate::pcs::linear_claim::LinearH;
        use crate::pcs::transcript::Transcript;

        let mut rng = StdRng::seed_from_u64(5);
        let full_vals: Vec<i64> = (0..8).map(|_| rng.random::<i64>() % 50).collect();
        let full = Cell::new("full", 8, 1, full_vals.clone());
        let row = Cell::new("row", 2, 1, full_vals[4..6].to_vec());

        let mut seg = CellSegment::seal(&[full, row], Params::default());
        let com = seg.commitment();

        // The tie's random linear combination has the slice's length.
        let r: Vec<Fp> = (0..2)
            .map(|_| Fp::new(rng.random::<u64>() % 0xFFFF_FFFF_0000_0001))
            .collect();
        let h_row = LinearH::Dense(r.clone());
        let e_full = LinearH::Block {
            start: 4,
            values: r.clone(),
            len: 8,
        };

        let mut tr = Transcript::new(&new_challenger());
        let (b_row, proof_row) = seg.claim_linear("row", 0, &h_row, &mut tr);
        let (b_full, proof_full) = seg.claim_linear("full", 0, &e_full, &mut tr);
        assert_eq!(b_row, b_full, "both sides of the tie agree");

        let claims = seg.claims().to_vec();
        let proof = seg.prove(&mut new_challenger());
        let mut vch = new_challenger();
        assert!(verify(&com, &Claims::new(&claims), &proof, &mut vch));

        // Replay both sumchecks against the recorded point openings.
        let mut trv = Transcript::new(&new_challenger());
        let (zr, cr) = linear_verify(&proof_row, b_row, &mut trv).expect("row sumcheck");
        let vr = claim_value_at(&com, &Claims::new(&claims), "row", &zr).expect("row opening");
        assert!(linear_finish(&h_row, &zr, cr, vr));

        let (zf, cf) = linear_verify(&proof_full, b_full, &mut trv).expect("full sumcheck");
        let vf = claim_value_at(&com, &Claims::new(&claims), "full", &zf).expect("full opening");
        assert!(linear_finish(&e_full, &zf, cf, vf));

        // A wrong opened value breaks the terminal identity.
        assert!(!linear_finish(&h_row, &zr, cr, vr + Ext::ONE));
        // A wrong claim value breaks the first sumcheck round.
        let mut trb = Transcript::new(&new_challenger());
        assert!(linear_verify(&proof_row, b_row + Ext::ONE, &mut trb).is_none());
        // The support-only `e` evaluation matches the dense form.
        let mut dense_e = Fp::zero_vec(8);
        dense_e[4..6].copy_from_slice(&r);
        assert_eq!(e_full.eval_at(&zf), LinearH::Dense(dense_e).eval_at(&zf));
    }

    /// Peak-memory / timing probe for one realistic segment: a 2^18-row cell plus
    /// a 2^18-long linear claim (the `tie_row` primitive). Run with
    /// `cargo test --release --lib gkr::segment::tests::segment_probe -- --ignored --nocapture`
    /// under `/usr/bin/time -l` to read the resident-set maximum.
    #[test]
    #[ignore = "memory probe: run explicitly with --ignored"]
    fn segment_probe() {
        let m = 18;
        let n = 1usize << m;
        let rng = &mut StdRng::seed_from_u64(77);
        let vals: Vec<i64> = (0..n).map(|_| rng.random::<i64>() % 1000).collect();
        let c = Cell::new("c", n, 1, vals);
        println!("cell cells: {n} ({:.1} MB as i64)", n as f64 * 8.0 / 1e6);

        let mut seg = CellSegment::seal(&[c], Params::default());
        println!("stacked variables: {}", seg.commitment().pcs.m);

        let h = crate::pcs::linear_claim::LinearH::Dense(
            (0..n)
                .map(|_| Fp::new(rng.random::<u64>() % 0xFFFF_FFFF_0000_0001))
                .collect(),
        );
        let mut tr = Transcript::new(&new_challenger());
        let started = std::time::Instant::now();
        let (b, _) = seg.claim_linear("c", 0, &h, &mut tr);
        println!(
            "linear claim over 2^{m}: {:?}, b = {b:?}",
            started.elapsed()
        );

        let commitment = seg.commitment();
        let claims = seg.claims().to_vec();
        let started = std::time::Instant::now();
        let proof = seg.prove(&mut new_challenger());
        println!(
            "segment proof: {:?}, {} bytes",
            started.elapsed(),
            bincode::serialize(&proof).map(|v| v.len()).unwrap_or(0)
        );

        let started = std::time::Instant::now();
        let mut vch = new_challenger();
        assert!(verify(&commitment, &Claims::new(&claims), &proof, &mut vch));
        println!("verify: {:?}", started.elapsed());
    }

    #[test]
    fn matmul_claim_roundtrip_and_soundness() {
        // A: 4x4, B: 4x2, C = A·B: 4x2, all row-major flat cells.
        let (ln, lm, lp) = (2usize, 2usize, 1usize);
        let mut a_vals = vec![0i64; 16];
        let mut b_vals = vec![0i64; 8];
        for i in 0..16 {
            a_vals[i] = (i as i64 % 5) - 2;
        }
        for i in 0..8 {
            b_vals[i] = (i as i64 % 3) - 1;
        }
        let c_vals = matmul_i64(&a_vals, &b_vals, 4, 4, 2);

        let cells = |c: &[i64]| {
            vec![
                Cell::new("A", 16, 1, a_vals.clone()),
                Cell::new("B", 8, 1, b_vals.clone()),
                Cell::new("C", 8, 1, c.to_vec()),
            ]
        };

        let mut seg = CellSegment::seal(&cells(&c_vals), Params::default());
        let com = seg.commitment();
        let (a, b, c) = (seg.id("A"), seg.id("B"), seg.id("C"));

        let mut tr = Transcript::new(&new_challenger());
        let whole = (View::Whole, View::Whole, View::Whole);
        let proof = claim_matmul(
            &mut seg,
            (a, b, c),
            (&whole.0, &whole.1, &whole.2),
            &mut tr,
            (ln, lm, lp),
        );

        let claims = seg.claims().to_vec();
        let wproof = seg.prove(&mut new_challenger());
        assert!(verify(&com, &Claims::new(&claims), &wproof, &mut new_challenger()));

        let mut vtr = Transcript::new(&new_challenger());
        assert!(verify_matmul(
            &com,
            &Claims::new(&claims),
            (a, b, c),
            (&whole.0, &whole.1, &whole.2),
            &proof,
            &mut vtr
        ));

        // A wrong product is rejected: the sumcheck cannot start from its C̃(r,s).
        let mut wrong = c_vals.clone();
        wrong[0] += 1;
        let mut bad_seg = CellSegment::seal(&cells(&wrong), Params::default());
        let bad_com = bad_seg.commitment();
        let bad_proof = claim_matmul(
            &mut bad_seg,
            (a, b, c),
            (&whole.0, &whole.1, &whole.2),
            &mut Transcript::new(&new_challenger()),
            (ln, lm, lp),
        );
        let bad_claims = bad_seg.claims().to_vec();
        let bad_w = bad_seg.prove(&mut new_challenger());
        assert!(verify(&bad_com, &Claims::new(&bad_claims), &bad_w, &mut new_challenger()));
        let mut vtr = Transcript::new(&new_challenger());
        assert!(!verify_matmul(
            &bad_com,
            &Claims::new(&bad_claims),
            (a, b, c),
            (&whole.0, &whole.1, &whole.2),
            &bad_proof,
            &mut vtr
        ));
    }

    #[test]
    fn matmul_over_views_matches_the_attention_layout() {
        // `scores`: dot = kh · qh with `k` laid out [L=2, H=2, D=2] and `q` the
        // same. One head is a gather of `k` (fixing the head bits, dropping the
        // position stride into the low bits) and a block of `q`.
        let (l, h, d) = (2usize, 2usize, 2usize);
        let ln = 1; // positions (lq = L)
        let lp = 0; // one query row
                    // k[q][head][d] and q[q][head][d].
        let k_vals: Vec<i64> = (0..(l * h * d) as i64).map(|i| i % 5 - 2).collect();
        let q_vals: Vec<i64> = (0..(l * h * d) as i64).map(|i| i % 3 - 1).collect();

        // head 1, query position 0.
        let hi = 1usize;
        let li = 0usize;
        // kh[t][j] = k[(t·H + hi)·D + j]  → logical bits [j (log D), t (log L)]
        let kh: Vec<i64> = (0..l)
            .flat_map(|t| {
                let s = (t * h + hi) * d;
                k_vals[s..s + d].to_vec()
            })
            .collect();
        let qh: Vec<i64> = q_vals[((li * h) + hi) * d..((li * h) + hi + 1) * d].to_vec();
        let dot: Vec<i64> = (0..l)
            .map(|t| (0..d).map(|j| kh[t * d + j] * qh[j]).sum())
            .collect();

        let n_k = l * h * d; // 8 → m = 3
        let n_q = l * h * d;
        let n_dot = l; // 2 → m = 1
        let cells = vec![
            Cell::new("k", n_k, 1, k_vals.clone()),
            Cell::new("q", n_q, 1, q_vals.clone()),
            Cell::new("dot", n_dot, 1, dot.clone()),
        ];
        let mut seg = CellSegment::seal(&cells, Params::default());
        let com = seg.commitment();
        let (ck, cq, cd) = (seg.id("k"), seg.id("q"), seg.id("dot"));

        // k's view: logical bit j (log d) → cell bit j; logical bit t (log l) →
        // cell bit log d + log h + t; cell bits [log d, log d+log h) fixed to hi.
        let log_d = d.trailing_zeros() as usize;
        let log_h = h.trailing_zeros() as usize;
        let log_l = l.trailing_zeros() as usize;
        let mut map: Vec<usize> = (0..log_d).collect();
        map.extend((0..log_l).map(|t| log_d + log_h + t));
        let fixed: Vec<(usize, bool)> = (0..log_h)
            .map(|i| (log_d + i, (hi >> i) & 1 == 1))
            .collect();
        let vk = View::gather(map, fixed);
        // q's head block.
        let vq = View::block(n_q.trailing_zeros() as usize, ((li * h) + hi) * d, log_d);
        let vd = View::Whole;

        let mut tr = Transcript::new(&new_challenger());
        let proof = claim_matmul(
            &mut seg,
            (ck, cq, cd),
            (&vk, &vq, &vd),
            &mut tr,
            (ln, log_d, lp),
        );
        let claims = seg.claims().to_vec();
        let wproof = seg.prove(&mut new_challenger());
        assert!(verify(&com, &Claims::new(&claims), &wproof, &mut new_challenger()));
        let mut vtr = Transcript::new(&new_challenger());
        assert!(verify_matmul(
            &com,
            &Claims::new(&claims),
            (ck, cq, cd),
            (&vk, &vq, &vd),
            &proof,
            &mut vtr
        ));

        // A wrong dot is rejected.
        let mut bad_dot = dot.clone();
        bad_dot[0] += 1;
        let bad_cells = vec![
            Cell::new("k", n_k, 1, k_vals),
            Cell::new("q", n_q, 1, q_vals),
            Cell::new("dot", n_dot, 1, bad_dot),
        ];
        let mut bad = CellSegment::seal(&bad_cells, Params::default());
        let bad_com = bad.commitment();
        let bad_proof = claim_matmul(
            &mut bad,
            (ck, cq, cd),
            (&vk, &vq, &vd),
            &mut Transcript::new(&new_challenger()),
            (ln, log_d, lp),
        );
        let bad_claims = bad.claims().to_vec();
        let bad_w = bad.prove(&mut new_challenger());
        assert!(verify(&bad_com, &Claims::new(&bad_claims), &bad_w, &mut new_challenger()));
        let mut vtr = Transcript::new(&new_challenger());
        assert!(!verify_matmul(
            &bad_com,
            &Claims::new(&bad_claims),
            (ck, cq, cd),
            (&vk, &vq, &vd),
            &bad_proof,
            &mut vtr
        ));
    }

    fn matmul_i64(a: &[i64], b: &[i64], n: usize, m: usize, p: usize) -> Vec<i64> {
        let mut c = vec![0i64; n * p];
        for i in 0..n {
            for j in 0..p {
                let mut acc = 0i64;
                for k in 0..m {
                    acc += a[i * m + k] * b[k * p + j];
                }
                c[i * p + j] = acc;
            }
        }
        c
    }

    #[test]
    fn selection_binds_rows_to_the_choice() {
        use crate::pcs::transcript::{new_challenger, Transcript};
        use crate::pcs::whir_stacked::Params;

        // Four positions, two experts, laid out flat the way the trace stores cells:
        // expert 0 selected by rows 0 and 2, expert 1 by rows 1 and 3.
        let (rows, experts) = (4usize, 2usize);
        let choice: Vec<i64> = vec![1, 0, 0, 1, 1, 0, 0, 1];
        let cells = vec![Cell::new("choice", rows, experts, choice.clone())];

        let mut seg = crate::gkr::plan::Plan::new(&cells).seal(Params::default());
        let com = seg.commitment();
        let c_choice = seg.id("choice");
        let mut tr = Transcript::new(&new_challenger());
        let proof = claim_selection(&mut seg, c_choice, rows, experts, 0, &[0, 2], &mut tr);
        let claims = seg.claims().to_vec();
        let wproof = seg.prove(&mut new_challenger());
        assert!(verify(&com, &Claims::new(&claims), &wproof, &mut new_challenger()));
        let mut vtr = Transcript::new(&new_challenger());
        assert!(verify_selection(&com, &Claims::new(&claims), &proof, &mut vtr));

        // A listed row that is not selected, and a list shorter than the selected set.
        for listed in [vec![0usize, 1], vec![0]] {
            let mut bad = crate::gkr::plan::Plan::new(&cells).seal(Params::default());
            let bad_com = bad.commitment();
            let mut btr = Transcript::new(&new_challenger());
            let bad_proof = claim_selection(&mut bad, c_choice, rows, experts, 0, &listed, &mut btr);
            let bad_claims = bad.claims().to_vec();
            let _ = bad.prove(&mut new_challenger());
            let mut vtr = Transcript::new(&new_challenger());
            assert!(
                !verify_selection(&bad_com, &Claims::new(&bad_claims), &bad_proof, &mut vtr),
                "{listed:?}"
            );
        }

        // A list that is not strictly increasing.
        let mut unsorted = crate::gkr::plan::Plan::new(&cells).seal(Params::default());
        let unsorted_com = unsorted.commitment();
        let mut btr = Transcript::new(&new_challenger());
        let mut p2 = claim_selection(&mut unsorted, c_choice, rows, experts, 0, &[0, 2], &mut btr);
        p2.idx = vec![2, 0];
        let u_claims = unsorted.claims().to_vec();
        let _ = unsorted.prove(&mut new_challenger());
        let mut vtr = Transcript::new(&new_challenger());
        assert!(!verify_selection(&unsorted_com, &Claims::new(&u_claims), &p2, &mut vtr));
    }

    #[test]
    fn gather_and_scatter_add_roundtrip() {
        use crate::pcs::transcript::{new_challenger, Transcript};
        use crate::pcs::whir_stacked::Params;

        // `src` is four positions of two values; expert 0 ran on rows [0, 2] and expert 1
        // on rows [1, 3], so each expert cell holds two rows and the combine scatters
        // them back.
        let cols = 2usize;
        let src: Vec<i64> = vec![10, 11, 20, 21, 30, 31, 40, 41];
        let idx0 = vec![0usize, 2];
        let idx1 = vec![1usize, 3];
        let gathered = |idx: &[usize]| -> Vec<i64> {
            idx.iter()
                .flat_map(|&r| [src[r * cols], src[r * cols + 1]])
                .collect()
        };
        let (g0, g1) = (gathered(&idx0), gathered(&idx1));
        let mut moe = vec![0i64; src.len()];
        for (j, &r) in idx0.iter().enumerate() {
            moe[r * cols] += g0[j * cols];
            moe[r * cols + 1] += g0[j * cols + 1];
        }
        for (j, &r) in idx1.iter().enumerate() {
            moe[r * cols] += g1[j * cols];
            moe[r * cols + 1] += g1[j * cols + 1];
        }

        let cells = vec![
            Cell::new("src", 4, cols, src.clone()),
            Cell::new("g0", 2, cols, g0.clone()),
            Cell::new("g1", 2, cols, g1.clone()),
            Cell::new("moe", 4, cols, moe.clone()),
        ];
        let mut seg = crate::gkr::plan::Plan::new(&cells).seal(Params::default());
        let com = seg.commitment();
        let (c_src, c_g0, c_g1, c_moe) = (
            seg.id("src"),
            seg.id("g0"),
            seg.id("g1"),
            seg.id("moe"),
        );

        let mut tr = Transcript::new(&new_challenger());
        let gather0 = claim_gather(&mut seg, c_g0, c_src, cols, &idx0, &mut tr);
        let gather1 = claim_gather(&mut seg, c_g1, c_src, cols, &idx1, &mut tr);
        let combine = claim_scatter_add(
            &mut seg,
            c_moe,
            &[(c_g0, idx0.clone()), (c_g1, idx1.clone())],
            cols,
            &mut tr,
        );
        let claims = seg.claims().to_vec();
        let wproof = seg.prove(&mut new_challenger());
        assert!(verify(&com, &Claims::new(&claims), &wproof, &mut new_challenger()));
        // One transcript for all three: they were claimed in this order.
        let claims = Claims::new(&claims);
        let mut vtr = Transcript::new(&new_challenger());
        assert!(verify_gather(&com, &claims, &gather0, &mut vtr));
        assert!(verify_gather(&com, &claims, &gather1, &mut vtr));
        assert!(verify_scatter_add(&com, &claims, &combine, &mut vtr));

        // A gather that mixes up the rows is rejected.
        let mut bad = {
            let cells = vec![
                Cell::new("src", 4, cols, src.clone()),
                Cell::new("g0", 2, cols, gathered(&[2, 0])),
                Cell::new("moe", 4, cols, moe.clone()),
            ];
            crate::gkr::plan::Plan::new(&cells).seal(Params::default())
        };
        let bad_com = bad.commitment();
        let mut btr = Transcript::new(&new_challenger());
        let bad_gather = claim_gather(&mut bad, c_g0, c_src, cols, &idx0, &mut btr);
        let bad_claims = bad.claims().to_vec();
        let _ = bad.prove(&mut new_challenger());
        let mut vtr = Transcript::new(&new_challenger());
        assert!(!verify_gather(&bad_com, &Claims::new(&bad_claims), &bad_gather, &mut vtr));

        // A combine whose output misses one expert's contribution is rejected.
        let mut bad_moe = moe.clone();
        bad_moe[3] += 1;
        let mut bad = {
            let cells = vec![
                Cell::new("g0", 2, cols, g0),
                Cell::new("g1", 2, cols, g1),
                Cell::new("moe", 4, cols, bad_moe),
            ];
            crate::gkr::plan::Plan::new(&cells).seal(Params::default())
        };
        let bad_com = bad.commitment();
        let (b_g0, b_g1, b_moe) = (bad.id("g0"), bad.id("g1"), bad.id("moe"));
        let mut btr = Transcript::new(&new_challenger());
        let bad_combine = claim_scatter_add(
            &mut bad,
            b_moe,
            &[(b_g0, idx0), (b_g1, idx1)],
            cols,
            &mut btr,
        );
        let bad_claims = bad.claims().to_vec();
        let _ = bad.prove(&mut new_challenger());
        let mut vtr = Transcript::new(&new_challenger());
        assert!(!verify_scatter_add(
            &bad_com,
            &Claims::new(&bad_claims),
            &bad_combine,
            &mut vtr
        ));
    }

    #[test]
    fn add_claim_roundtrip_and_soundness() {
        let mut rng = StdRng::seed_from_u64(9);
        let n = 8;
        let a: Vec<i64> = (0..n).map(|_| rng.random::<i64>() % 40 - 20).collect();
        let b: Vec<i64> = (0..n).map(|_| rng.random::<i64>() % 40 - 20).collect();
        let c: Vec<i64> = (0..n).map(|_| rng.random::<i64>() % 40 - 20).collect();
        let out: Vec<i64> = (0..n).map(|k| a[k] + b[k] + c[k]).collect();

        let mk = |o: &[i64]| {
            vec![
                Cell::new("a", n, 1, a.clone()),
                Cell::new("b", n, 1, b.clone()),
                Cell::new("c", n, 1, c.clone()),
                Cell::new("out", n, 1, o.to_vec()),
            ]
        };

        let mut seg = CellSegment::seal(&mk(&out), Params::default());
        let com = seg.commitment();
        let (ca, cb, cc, co) = (seg.id("a"), seg.id("b"), seg.id("c"), seg.id("out"));

        let mut tr = Transcript::new(&new_challenger());
        let proof = claim_add(&mut seg, co, &[ca, cb, cc], &mut tr);

        let claims = seg.claims().to_vec();
        let wproof = seg.prove(&mut new_challenger());
        assert!(verify(&com, &Claims::new(&claims), &wproof, &mut new_challenger()));

        let mut vtr = Transcript::new(&new_challenger());
        assert!(verify_add(&com, &Claims::new(&claims), &proof, &mut vtr));

        // A wrong sum is rejected at the sumcheck's first round.
        let mut wrong = out.clone();
        wrong[3] += 1;
        let mut bad = CellSegment::seal(&mk(&wrong), Params::default());
        let bad_com = bad.commitment();
        let bad_proof = claim_add(
            &mut bad,
            co,
            &[ca, cb, cc],
            &mut Transcript::new(&new_challenger()),
        );
        let bad_claims = bad.claims().to_vec();
        let bad_w = bad.prove(&mut new_challenger());
        assert!(verify(&bad_com, &Claims::new(&bad_claims), &bad_w, &mut new_challenger()));
        let mut vtr = Transcript::new(&new_challenger());
        assert!(!verify_add(&bad_com, &Claims::new(&bad_claims), &bad_proof, &mut vtr));
    }

    #[test]
    fn weighted_sum_row_roundtrip_and_soundness() {
        // seq = 1, experts = 2, hidden = 4.
        let experts = 2;
        let hidden = 4;
        let t0 = vec![1i64, 2, 3, 4];
        let t1 = vec![5i64, 6, 7, 8];
        let choice = vec![2i64, 3];
        let out: Vec<i64> = (0..hidden)
            .map(|j| choice[0] * t0[j] + choice[1] * t1[j])
            .collect();

        let mk = |o: &[i64]| {
            vec![
                Cell::new("t0", hidden, 1, t0.clone()),
                Cell::new("t1", hidden, 1, t1.clone()),
                Cell::new("choice", experts, 1, choice.clone()),
                Cell::new("out", hidden, 1, o.to_vec()),
            ]
        };

        let mut seg = CellSegment::seal(&mk(&out), Params::default());
        let com = seg.commitment();
        let (c0, c1) = (seg.id("t0"), seg.id("t1"));
        let (cc, co) = (seg.id("choice"), seg.id("out"));

        let mut tr = Transcript::new(&new_challenger());
        let proof = claim_weighted_sum(&mut seg, co, &[c0, c1], cc, 0, hidden, experts, &mut tr);

        let claims = seg.claims().to_vec();
        let wproof = seg.prove(&mut new_challenger());
        assert!(verify(&com, &Claims::new(&claims), &wproof, &mut new_challenger()));

        let mut vtr = Transcript::new(&new_challenger());
        assert!(verify_weighted_sum(&com, &Claims::new(&claims), &proof, &mut vtr));

        // A wrong combine is rejected.
        let mut wrong = out.clone();
        wrong[2] += 1;
        let mut bad = CellSegment::seal(&mk(&wrong), Params::default());
        let bad_com = bad.commitment();
        let bad_proof = claim_weighted_sum(
            &mut bad,
            co,
            &[c0, c1],
            cc,
            0,
            hidden,
            experts,
            &mut Transcript::new(&new_challenger()),
        );
        let bad_claims = bad.claims().to_vec();
        let bad_w = bad.prove(&mut new_challenger());
        assert!(verify(&bad_com, &Claims::new(&bad_claims), &bad_w, &mut new_challenger()));
        let mut vtr = Transcript::new(&new_challenger());
        assert!(!verify_weighted_sum(
            &bad_com,
            &Claims::new(&bad_claims),
            &bad_proof,
            &mut vtr
        ));
    }

    #[test]
    fn reshape_roundtrip_and_soundness() {
        let vals = vec![3i64, -1, 4, -1, 5, -9, 2, 6];
        let mk = |o: &[i64]| {
            vec![
                Cell::new("in", vals.len(), 1, vals.clone()),
                Cell::new("out", vals.len(), 1, o.to_vec()),
            ]
        };

        let mut seg = CellSegment::seal(&mk(&vals), Params::default());
        let com = seg.commitment();
        let (ci, co) = (seg.id("in"), seg.id("out"));
        let proof = claim_reshape(&mut seg, ci, co, &mut Transcript::new(&new_challenger()));

        let claims = seg.claims().to_vec();
        let wproof = seg.prove(&mut new_challenger());
        assert!(verify(&com, &Claims::new(&claims), &wproof, &mut new_challenger()));
        let mut vtr = Transcript::new(&new_challenger());
        assert!(verify_reshape(&com, &Claims::new(&claims), &proof, &mut vtr));

        let mut wrong = vals.clone();
        wrong[5] += 1;
        let mut bad = CellSegment::seal(&mk(&wrong), Params::default());
        let bad_com = bad.commitment();
        let bad_proof = claim_reshape(&mut bad, ci, co, &mut Transcript::new(&new_challenger()));
        let bad_claims = bad.claims().to_vec();
        let bad_w = bad.prove(&mut new_challenger());
        let mut vtr = Transcript::new(&new_challenger());
        assert!(!verify_reshape(&bad_com, &Claims::new(&bad_claims), &bad_proof, &mut vtr));
        // The tampered segment still proves its own (wrong) data.
        assert!(verify(&bad_com, &Claims::new(&bad_claims), &bad_w, &mut new_challenger()));
    }

    #[test]
    fn mul_claim_roundtrip_and_soundness() {
        let n = 8;
        let a: Vec<i64> = (0..n).map(|i| (i as i64 % 5) - 2).collect();
        let b: Vec<i64> = (0..n).map(|i| (i as i64 % 3) - 1).collect();
        let c: Vec<i64> = (0..n).map(|i| a[i] * b[i]).collect();

        let mk = |p: &[i64]| {
            vec![
                Cell::new("a", n, 1, a.clone()),
                Cell::new("b", n, 1, b.clone()),
                Cell::new("c", n, 1, p.to_vec()),
            ]
        };

        let mut seg = CellSegment::seal(&mk(&c), Params::default());
        let com = seg.commitment();
        let (ca, cb, cc) = (seg.id("a"), seg.id("b"), seg.id("c"));
        let proof = claim_mul(
            &mut seg,
            (ca, cb, cc),
            &mut Transcript::new(&new_challenger()),
        );

        let claims = seg.claims().to_vec();
        let wproof = seg.prove(&mut new_challenger());
        assert!(verify(&com, &Claims::new(&claims), &wproof, &mut new_challenger()));
        let mut vtr = Transcript::new(&new_challenger());
        assert!(verify_mul(&com, &Claims::new(&claims), &proof, &mut vtr));

        // One wrong product entry breaks the claim.
        let mut wrong = c.clone();
        wrong[2] += 1;
        let mut bad = CellSegment::seal(&mk(&wrong), Params::default());
        let bad_com = bad.commitment();
        let bad_proof = claim_mul(
            &mut bad,
            (ca, cb, cc),
            &mut Transcript::new(&new_challenger()),
        );
        let bad_claims = bad.claims().to_vec();
        let bad_w = bad.prove(&mut new_challenger());
        assert!(verify(&bad_com, &Claims::new(&bad_claims), &bad_w, &mut new_challenger()));
        let mut vtr = Transcript::new(&new_challenger());
        assert!(!verify_mul(&bad_com, &Claims::new(&bad_claims), &bad_proof, &mut vtr));

        // The zero-sum trap: two compensating errors keep `Σ(a·b − c) = 0`, so a
        // zero-sum formulation would accept them. Only `c̃(r) = Σ eq(r,i)a_i b_i`
        // rejects this.
        let mut compensating = c.clone();
        compensating[1] += 1;
        compensating[2] -= 1;
        assert_eq!(compensating.iter().sum::<i64>(), c.iter().sum::<i64>());
        let mut trap = CellSegment::seal(&mk(&compensating), Params::default());
        let trap_com = trap.commitment();
        let trap_proof = claim_mul(
            &mut trap,
            (ca, cb, cc),
            &mut Transcript::new(&new_challenger()),
        );
        let trap_claims = trap.claims().to_vec();
        let trap_w = trap.prove(&mut new_challenger());
        assert!(verify(
            &trap_com,
            &Claims::new(&trap_claims),
            &trap_w,
            &mut new_challenger()
        ));
        let mut vtr = Transcript::new(&new_challenger());
        assert!(
            !verify_mul(&trap_com, &Claims::new(&trap_claims), &trap_proof, &mut vtr),
            "an equal-sum tamper must be rejected"
        );
    }

    #[test]
    fn sum_squares_roundtrip_and_soundness() {
        let x = vec![1i64, 2, 3, 4, -5, 6, 7, 8];
        let mk = |v: &[i64]| vec![Cell::new("x", v.len(), 1, v.to_vec())];

        let mut seg = CellSegment::seal(&mk(&x), Params::default());
        let com = seg.commitment();
        let cx = seg.id("x");
        let proof = claim_sum_squares(&mut seg, cx, &mut Transcript::new(&new_challenger()));
        assert_eq!(proof.sum, Ext::from(Fp::new(204)));

        let claims = seg.claims().to_vec();
        let wproof = seg.prove(&mut new_challenger());
        assert!(verify(&com, &Claims::new(&claims), &wproof, &mut new_challenger()));
        let mut vtr = Transcript::new(&new_challenger());
        assert!(verify_sum_squares(&com, &Claims::new(&claims), &proof, &mut vtr));

        // A tampered vector yields a different sum, which the op's reciprocal
        // consistency check would catch; and a proof with a wrong claimed sum is
        // rejected outright.
        let mut wrong = x.clone();
        wrong[0] += 1;
        let mut bad = CellSegment::seal(&mk(&wrong), Params::default());
        let bad_com = bad.commitment();
        let bad_proof = claim_sum_squares(&mut bad, cx, &mut Transcript::new(&new_challenger()));
        assert_ne!(bad_proof.sum, proof.sum);
        let bad_claims = bad.claims().to_vec();
        let mut vtr = Transcript::new(&new_challenger());
        // Self-consistent against its own (tampered) root — the mismatch lives in
        // the sum it reports, which the norm op's reciprocal check consumes.
        assert!(verify_sum_squares(
            &bad_com,
            &Claims::new(&bad_claims),
            &bad_proof,
            &mut vtr
        ));

        let mut off_by_one = proof.clone();
        off_by_one.sum += Ext::ONE;
        let mut vtr = Transcript::new(&new_challenger());
        assert!(!verify_sum_squares(&com, &Claims::new(&claims), &off_by_one, &mut vtr));
    }

    #[test]
    fn planned_segment_with_derived_cells() {
        // The norm op's shape: x, gamma (weights), and the derived h = x⊙γ, y = h·inv_q.
        let d = 3;
        let n = 1usize << d;
        let x: Vec<i64> = (0..n).map(|i| (i as i64 % 5) - 2).collect();
        let gamma = vec![3i64; n];
        let inv_q = 2i64;
        let h: Vec<i64> = x.iter().map(|&v| v * gamma[0]).collect();
        let y: Vec<i64> = h.iter().map(|&v| v * inv_q).collect();

        // Pass 1: plan. Two independent writers of `h` must agree.
        let mut plan = SegmentCells::new();
        let id_x = plan.cell("x", n, 1, x.clone());
        let id_g = plan.cell("gamma", n, 1, gamma.clone());
        let id_h = plan.cell("h", n, 1, h.clone());
        assert_eq!(plan.cell("h", n, 1, h.clone()), id_h, "idempotent");
        let id_y = plan.cell("y", n, 1, y.clone());
        assert_eq!(plan.len(), 4);

        let mut seg = plan.seal(Params::default());
        assert_eq!(
            (seg.id("x"), seg.id("gamma"), seg.id("h")),
            (id_x, id_g, id_h)
        );
        assert_eq!(seg.id("y"), id_y);
        let com = seg.commitment();

        // Pass 2: claim.
        let mut tr = Transcript::new(&new_challenger());
        let ss = claim_sum_squares(&mut seg, id_x, &mut tr);
        let mul = claim_mul(&mut seg, (id_x, id_g, id_h), &mut tr);

        // y = inv_q · h, checked at one point.
        tr.observe_val(Fp::new(id_h as u64));
        tr.observe_val(Fp::new(id_y as u64));
        let r: Vec<Ext> = (0..d).map(|_| tr.sample_ext()).collect();
        let h_val = seg.claim_id(id_h, &[0], &r)[0];
        let y_val = seg.claim_id(id_y, &[0], &r)[0];
        assert_eq!(y_val, Ext::from(Fp::new(inv_q as u64)) * h_val);

        let claims = seg.claims().to_vec();
        let wproof = seg.prove(&mut new_challenger());
        assert!(verify(&com, &Claims::new(&claims), &wproof, &mut new_challenger()));

        // Verifier side.
        let mut vtr = Transcript::new(&new_challenger());
        assert!(verify_sum_squares(&com, &Claims::new(&claims), &ss, &mut vtr));
        assert!(verify_mul(&com, &Claims::new(&claims), &mul, &mut vtr));
        vtr.observe_val(Fp::new(id_h as u64));
        vtr.observe_val(Fp::new(id_y as u64));
        let vr: Vec<Ext> = (0..d).map(|_| vtr.sample_ext()).collect();
        assert_eq!(vr, r);
        let vh = claim_value_at_id(&com, &Claims::new(&claims), id_h, &r).unwrap();
        let vy = claim_value_at_id(&com, &Claims::new(&claims), id_y, &r).unwrap();
        assert_eq!(vy, Ext::from(Fp::new(inv_q as u64)) * vh);

        // A segment whose `y` is not `inv_q · h` breaks the op's check.
        let mut wrong_plan = SegmentCells::new();
        wrong_plan.cell("x", n, 1, x.clone());
        wrong_plan.cell("gamma", n, 1, gamma.clone());
        wrong_plan.cell("h", n, 1, h.clone());
        let mut wy = y.clone();
        wy[2] += 1;
        wrong_plan.cell("y", n, 1, wy);
        let mut bad = wrong_plan.seal(Params::default());
        let bad_com = bad.commitment();
        let _ = claim_mul(
            &mut bad,
            (id_x, id_g, id_h),
            &mut Transcript::new(&new_challenger()),
        );
        let _ = claim_sum_squares(&mut bad, id_x, &mut Transcript::new(&new_challenger()));
        let mut btr = Transcript::new(&new_challenger());
        btr.observe_val(Fp::new(id_h as u64));
        btr.observe_val(Fp::new(id_y as u64));
        let br: Vec<Ext> = (0..d).map(|_| btr.sample_ext()).collect();
        bad.claim_id(id_h, &[0], &br);
        bad.claim_id(id_y, &[0], &br);
        let bclaims = bad.claims().to_vec();
        let bh = claim_value_at_id(&bad_com, &Claims::new(&bclaims), id_h, &br).unwrap();
        let by = claim_value_at_id(&bad_com, &Claims::new(&bclaims), id_y, &br).unwrap();
        assert_ne!(by, Ext::from(Fp::new(inv_q as u64)) * bh);
    }

    #[test]
    fn two_segments_are_independent() {
        let mut rng = StdRng::seed_from_u64(3);
        let a = cell("a", 8, 2, &mut rng);
        let b = cell("b", 8, 2, &mut rng);
        let z = rand_point(&mut rng, 3);

        let mut s0 = CellSegment::seal(std::slice::from_ref(&a), Params::default());
        s0.claim("a", &z);
        let c0 = s0.commitment();
        let claims0 = s0.claims().to_vec();
        let p0 = s0.prove(&mut new_challenger());

        let mut s1 = CellSegment::seal(std::slice::from_ref(&b), Params::default());
        s1.claim("b", &z);
        let c1 = s1.commitment();
        let claims1 = s1.claims().to_vec();
        let p1 = s1.prove(&mut new_challenger());

        assert_ne!(c0.pcs.root, c1.pcs.root);

        let mut vch = new_challenger();
        assert!(verify(&c0, &Claims::new(&claims0), &p0, &mut vch));
        let mut vch = new_challenger();
        assert!(verify(&c1, &Claims::new(&claims1), &p1, &mut vch));

        // Each proof is bound to its own root.
        let mut vch = new_challenger();
        assert!(!verify(&c1, &Claims::new(&claims0), &p0, &mut vch));
        let mut vch = new_challenger();
        assert!(!verify(&c0, &Claims::new(&claims1), &p1, &mut vch));

        // An empty claim list fails closed instead of verifying vacuously.
        let mut vch = new_challenger();
        assert!(!verify(&c0, &Claims::new(&[]), &p0, &mut vch));
    }

    #[test]
    fn matmul_against_a_preshared_weight_root() {
        use crate::pcs::whir_stacked::Committer;

        // W: 2x2, B: 2x1, C = W·B.
        let w_vals = [1i64, 2, 3, 4];
        let b_vals = vec![2i64, 3];
        let c_vals = vec![
            w_vals[0] * b_vals[0] + w_vals[1] * b_vals[1],
            w_vals[2] * b_vals[0] + w_vals[3] * b_vals[1],
        ];

        let mut wc = Committer::new();
        wc.add_vec(
            &w_vals
                .iter()
                .map(|&x| Fp::new(x as u64))
                .collect::<Vec<_>>(),
        );
        let mut w_prov = wc.seal(Params::default());
        let w_com = w_prov.commitment().clone();

        let mut seg = CellSegment::seal(
            &[
                Cell::new("b", 2, 1, b_vals.clone()),
                Cell::new("c", 2, 1, c_vals.clone()),
            ],
            Params::default(),
        );
        let com = seg.commitment();
        let (cb, cc) = (seg.id("b"), seg.id("c"));

        let mut tr = Transcript::new(&new_challenger());
        let proof = claim_matmul_weight(
            &mut seg,
            &mut w_prov,
            0,
            &View::Whole,
            (cb, cc),
            (&View::Whole, &View::Whole),
            "W",
            &mut tr,
            (1, 1, 0),
        );

        let claims = seg.claims().to_vec();
        let wproof = seg.prove(&mut new_challenger());
        let wt_proof = w_prov.prove(&mut new_challenger());

        assert!(verify(&com, &Claims::new(&claims), &wproof, &mut new_challenger()));
        let mut vtr = Transcript::new(&new_challenger());
        assert!(verify_matmul_weight(
            &com,
            &Claims::new(&claims),
            &w_com,
            &wt_proof,
            &View::Whole,
            (&View::Whole, &View::Whole),
            &proof,
            &mut vtr
        ));

        // A wrong product is rejected.
        let mut bad_c = c_vals.clone();
        bad_c[0] += 1;
        let mut bad = CellSegment::seal(
            &[Cell::new("b", 2, 1, b_vals), Cell::new("c", 2, 1, bad_c)],
            Params::default(),
        );
        let bad_com = bad.commitment();
        let mut wc2 = Committer::new();
        wc2.add_vec(
            &w_vals
                .iter()
                .map(|&x| Fp::new(x as u64))
                .collect::<Vec<_>>(),
        );
        let mut w_prov2 = wc2.seal(Params::default());
        let bad_proof = claim_matmul_weight(
            &mut bad,
            &mut w_prov2,
            0,
            &View::Whole,
            (cb, cc),
            (&View::Whole, &View::Whole),
            "W",
            &mut Transcript::new(&new_challenger()),
            (1, 1, 0),
        );
        let bad_claims = bad.claims().to_vec();
        let mut vtr = Transcript::new(&new_challenger());
        assert!(!verify_matmul_weight(
            &bad_com,
            &Claims::new(&bad_claims),
            &w_com,
            &wt_proof,
            &View::Whole,
            (&View::Whole, &View::Whole),
            &bad_proof,
            &mut vtr
        ));
    }

    #[test]
    fn matmul_on_a_block_view_of_a_preshared_weight() {
        use crate::pcs::whir_stacked::Committer;

        // W is 4x2; the op uses rows [2,4) as a 2x2 matrix.
        let w_vals = [9i64, 9, 9, 9, 1, 2, 3, 4];
        let b_vals = vec![2i64, 3];
        // C = W_block · B with W_block = [[1,2],[3,4]].
        let c_vals = vec![2 + 2 * 3, 3 * 2 + 4 * 3];

        let mut wc = Committer::new();
        wc.add_vec(
            &w_vals
                .iter()
                .map(|&x| Fp::new(x as u64))
                .collect::<Vec<_>>(),
        );
        let mut w_prov = wc.seal(Params::default());
        let w_com = w_prov.commitment().clone();
        let m_w = w_prov.table_m(0);
        assert_eq!(m_w, 3, "eight entries padded to 2^3");

        let mut seg = CellSegment::seal(
            &[
                Cell::new("b", 2, 1, b_vals.clone()),
                Cell::new("c", 2, 1, c_vals.clone()),
            ],
            Params::default(),
        );
        let com = seg.commitment();
        let (cb, cc) = (seg.id("b"), seg.id("c"));
        // Rows [2,4) = the high row bit set, both columns.
        let view = View::block(m_w, 4, 2);

        let mut tr = Transcript::new(&new_challenger());
        let proof = claim_matmul_weight(
            &mut seg,
            &mut w_prov,
            0,
            &view,
            (cb, cc),
            (&View::Whole, &View::Whole),
            "W",
            &mut tr,
            (1, 1, 0),
        );
        let claims = seg.claims().to_vec();
        let wproof = seg.prove(&mut new_challenger());
        let wt_proof = w_prov.prove(&mut new_challenger());

        assert!(verify(&com, &Claims::new(&claims), &wproof, &mut new_challenger()));
        let mut vtr = Transcript::new(&new_challenger());
        assert!(verify_matmul_weight(
            &com,
            &Claims::new(&claims),
            &w_com,
            &wt_proof,
            &view,
            (&View::Whole, &View::Whole),
            &proof,
            &mut vtr
        ));

        // The whole-matrix view is not what the proof used, so it is rejected.
        let mut vtr = Transcript::new(&new_challenger());
        assert!(!verify_matmul_weight(
            &com,
            &Claims::new(&claims),
            &w_com,
            &wt_proof,
            &View::Whole,
            (&View::Whole, &View::Whole),
            &proof,
            &mut vtr
        ));
    }

}
