module

public import DCDL31.Core
@[expose] public section
set_option autoImplicit false
noncomputable section
open MeasureTheory Set Filter
open scoped Topology
namespace DCDL31

section Approximation
variable {Y ι J : Type*} [MeasurableSpace Y] {P : Measure Y} [IsProbabilityMeasure P]

/-- obligation: LEM-31-CLIP
Projection onto any interval containing the truth is a contraction towards it. -/
theorem clip_error {x y l r : ℝ} (hl : l ≤ y) (hr : y ≤ r) :
    |max l (min r x) - y| ≤ |x - y| := by
  rw [abs_le]
  constructor
  · have h₁ := neg_abs_le (x - y)
    have h₂ := abs_nonneg (x - y)
    have h₃ : y - |x - y| ≤ min r x := le_min (by linarith) (by linarith)
    linarith [le_max_right l (min r x)]
  · have h₁ : max l (min r x) ≤ y + |x - y| :=
      max_le (by linarith [abs_nonneg (x - y)])
        ((min_le_right r x).trans (by linarith [le_abs_self (x - y)]))
    linarith

/-- obligation: LEM-31-STRIPS
For a fixed architecture, index its finitely many strips by j. The signed distance
q j y is the grid coordinate minus the observed coordinate. The right endpoint
is excluded. No non-atomic or absolute-continuity assumption is needed. -/
theorem strip_approximation [Finite J] [Nonempty ι]
    {u : ι → Y → ℝ} {A R : ℝ} {δ : ℕ → ℝ} {q : J → Y → ℝ}
    {D : Set Y} (hsupp : ∀ᵐ y ∂P, y ∈ D)
    (hδ : Tendsto δ atTop (𝓝 0))
    (hint : ∀ i, Integrable (fun y => u i y ^ 2) P)
    (hb : ∀ i y, y ∈ D → u i y ^ 2 ≤ R)
    (hnet : ∀ k, ∃ i, ∀ y, y ∈ D → (∀ j, ¬ (0 < q j y ∧ q j y < δ k)) → |u i y| ≤ A) :
    (⨅ i, ∫ y, u i y ^ 2 ∂P) ≤ A ^ 2 := by
  choose idx hidx using hnet
  let g := fun k y => max (u (idx k) y ^ 2) (A ^ 2)
  have hg (k : ℕ) : Integrable (g k) P :=
    (hint (idx k)).sup (integrable_const _)
  have ht (y : Y) (hy : y ∈ D) : Tendsto (fun k => g k y) atTop (𝓝 (A ^ 2)) := by
    have hev : ∀ᶠ k in atTop, ∀ j, ¬ (0 < q j y ∧ q j y < δ k) := by
      apply eventually_all.mpr
      intro j
      by_cases hj : 0 < q j y
      · exact (hδ.eventually (gt_mem_nhds hj)).mono fun _ hk h => (not_lt.mpr hk.le) h.2
      · exact Eventually.of_forall fun _ h => hj h.1
    apply tendsto_const_nhds.congr'
    apply hev.mono
    intro k hk
    have h := hidx k y hy hk
    have hsq := pow_le_pow_left₀ (abs_nonneg _) h 2
    rw [sq_abs] at hsq
    exact (max_eq_right hsq).symm
  have hlim : Tendsto (fun k => ∫ y, g k y ∂P) atTop (𝓝 (A ^ 2)) := by
    have h := tendsto_integral_of_dominated_convergence (μ := P) (F := g)
      (f := fun _ => A ^ 2) (fun _ => max R (A ^ 2))
      (fun k => (hg k).aestronglyMeasurable) (integrable_const _)
      (fun k => hsupp.mono fun y hy => by
        rw [Real.norm_eq_abs, abs_of_nonneg ((sq_nonneg A).trans (le_max_right _ _))]
        exact max_le_max (hb (idx k) y hy) le_rfl)
      (hsupp.mono ht)
    simpa using h
  have hbb : BddBelow (range (fun i => ∫ y, u i y ^ 2 ∂P)) := by
    refine ⟨0, ?_⟩
    rintro _ ⟨i, rfl⟩
    exact integral_nonneg fun _ => sq_nonneg _
  apply ge_of_tendsto hlim
  exact Eventually.of_forall fun k => (ciInf_le hbb (idx k)).trans
    (integral_mono (hint (idx k)) (hg k) fun _ => le_max_left _ _)

end Approximation

section FiniteNet
variable {W I : Type*} [MeasurableSpace W] {ν : Measure W} [IsProbabilityMeasure ν]
    [Fintype I] [Nonempty I]

/-- obligation: LEM-31-NET
Finite exponential maximum bound. Duplicates may pad a smaller random net.
Z can be any integrable upper target covered by the net within r. -/
theorem finite_net_bound {X : I → W → ℝ} {Z : W → ℝ} {t r : ℝ}
    (ht : 0 < t) (hz : Integrable Z ν)
    (hcover : ∀ᵐ w ∂ν, ∃ i, Z w ≤ X i w + r)
    (hint : ∀ i, Integrable (fun w => Real.exp (t * X i w)) ν)
    (hmgf : ∀ i, (∫ w, Real.exp (t * X i w) ∂ν) ≤ 1) :
    (∫ w, Z w ∂ν) ≤ r + Real.log (Fintype.card I) / t := by
  let N : ℝ := Fintype.card I
  let b := t * r + Real.log N
  have hn : 0 < N := by unfold N; positivity
  let F := fun i w => Real.exp (t * X i w)
  have hs : Integrable (fun w => ∑ i, F i w) ν :=
    integrable_finsetSum _ (fun i _ => hint i)
  have hlin : Integrable (fun w => t * Z w + (1 - b)) ν :=
    (hz.const_mul t).add (integrable_const _)
  have hpoint : (∫ w, N * (t * Z w + (1 - b)) ∂ν) ≤ ∫ w, ∑ i, F i w ∂ν := by
    apply integral_mono_ae (hlin.const_mul N) hs
    apply hcover.mono
    intro w hw
    obtain ⟨i, hi⟩ := hw
    change N * (t * Z w + (1 - b)) ≤ ∑ j, F j w
    calc
      _ ≤ N * Real.exp (t * Z w - b) := mul_le_mul_of_nonneg_left
        (by linarith [Real.add_one_le_exp (t * Z w - b)]) hn.le
      _ = Real.exp (t * Z w - t * r) := by
        rw [show t * Z w - b = (t * Z w - t * r) - Real.log N by unfold b; ring,
            Real.exp_sub, Real.exp_log hn, mul_div_cancel₀ _ hn.ne']
      _ ≤ F i w := Real.exp_monotone (by linarith [mul_le_mul_of_nonneg_left hi ht.le])
      _ ≤ _ := Finset.single_le_sum (f := fun j => F j w)
        (fun j _ => (Real.exp_pos _).le) (Finset.mem_univ i)
  have hsum : (∫ w, ∑ i, F i w ∂ν) ≤ N := by
    rw [integral_finsetSum _ (fun i _ => hint i)]
    exact (Finset.sum_le_sum (fun i _ => hmgf i)).trans (by simp [N])
  have hh := hpoint.trans hsum
  have htz : Integrable (fun w => t * Z w) ν := hz.const_mul t
  rw [integral_const_mul, integral_add htz (integrable_const _), integral_const_mul,
      integral_const, probReal_univ, one_smul] at hh
  have hfin : t * (∫ w, Z w ∂ν) + (1 - b) ≤ 1 := by
    apply (mul_le_mul_iff_right₀ hn).mp
    rwa [mul_one]
  apply sub_le_iff_le_add'.mp
  apply (le_div_iff₀ ht).mpr
  unfold b at hfin
  change _ ≤ Real.log N
  linarith only [hfin]

end FiniteNet

section Oracle
variable {Ω Y ι : Type*} [MeasurableSpace Ω] [MeasurableSpace Y]
    {μ : Measure Ω} {P : Measure Y}
    [Nonempty ι]

/-- Expected excess loss for a fixed candidate on a fresh observation. -/
def risk (P : Measure Y) (γ : ι → Y → ℝ) (i : ι) : ℝ := ∫ y, γ i y ∂P

/-- Squared design norm of the residual difference. -/
def mse (P : Measure Y) (u : ι → Y → ℝ) (i : ι) : ℝ := ∫ y, u i y ^ 2 ∂P

/-- obligation: THM-31-CONDITIONAL
Conditional version of the revised oracle inequality. The random-error estimate
is an input. The empirical criterion is the excess loss, not its uncentered value.
No minimizing comparator is assumed to exist. -/
theorem conditional_oracle
    {u γ : ι → Y → ℝ} {emp : Ω → ι → ℝ} {fit : Ω → ι} {err : Ω → ℝ}
    {B S : ℝ}
    (hb : ∀ i, ∀ᵐ y ∂P, |u i y| ≤ 2 * B)
    (hu : ∀ i, Integrable (fun y => u i y ^ 2) P)
    (hg : ∀ i, Integrable (fun y => gap (u i y)) P)
    (hidentity : ∀ i, risk P γ i = ∫ y, gap (u i y) ∂P)
    (hfit : Integrable (fun ω => mse P u (fit ω)) μ)
    (he : Integrable err μ)
    (hem : ∀ i, Integrable (fun ω => emp ω i) μ)
    (hunbiased : ∀ i, (∫ ω, emp ω i ∂μ) = risk P γ i)
    (herm : ∀ i, ∀ᵐ ω ∂μ, emp ω (fit ω) ≤ emp ω i + err ω)
    (hoff : Integrable (fun ω => risk P γ (fit ω) - 2 * emp ω (fit ω)) μ)
    (hstoch : (∫ ω, risk P γ (fit ω) - 2 * emp ω (fit ω) ∂μ) ≤ S) :
    Real.exp (-(2 * B)) / 2 * (∫ ω, mse P u (fit ω) ∂μ) ≤
      S + Real.exp (2 * B) * (⨅ i, mse P u i) + 2 * (∫ ω, err ω ∂μ) := by
  let L := Real.exp (-(2 * B)) / 2
  let U := Real.exp (2 * B)
  let off := fun ω => risk P γ (fit ω) - 2 * emp ω (fit ω)
  have hc (i : ι) : L * mse P u i ≤ risk P γ i ∧ risk P γ i ≤ U / 2 * mse P u i :=
    population_curvature (γ := γ i) (hb i) (hu i) (hg i) (hidentity i)
  have hq (i : ι) : L * (∫ ω, mse P u (fit ω) ∂μ) ≤
      S + U * mse P u i + 2 * (∫ ω, err ω ∂μ) := by
    have hemp : Integrable (fun ω => 2 * emp ω i) μ := (hem i).const_mul _
    have herr : Integrable (fun ω => 2 * err ω) μ := he.const_mul _
    have hh : (∫ ω, L * mse P u (fit ω) ∂μ) ≤
        ∫ ω, (off ω + 2 * emp ω i) + 2 * err ω ∂μ := by
      apply integral_mono_ae (hfit.const_mul _) ((hoff.add hemp).add herr)
      apply (herm i).mono
      intro ω hω
      change L * mse P u (fit ω) ≤ off ω + 2 * emp ω i + 2 * err ω
      unfold off
      linarith only [hω, (hc (fit ω)).1]
    have hs : Integrable (fun ω => off ω + 2 * emp ω i) μ := hoff.add hemp
    have h₀ : Integrable off μ := hoff
    have h₁ : (∫ ω, off ω ∂μ) ≤ S := hstoch
    rw [integral_const_mul, integral_add hs herr, integral_add h₀ hemp,
        integral_const_mul, integral_const_mul, hunbiased i] at hh
    linarith only [hh, h₁, (hc i).2]
  have hU : 0 < U := Real.exp_pos _
  have hinf : (L * (∫ ω, mse P u (fit ω) ∂μ) - S - 2 * (∫ ω, err ω ∂μ)) / U
      ≤ ⨅ i, mse P u i := by
    apply le_ciInf
    intro i
    apply (div_le_iff₀ hU).mpr
    linarith only [hq i]
  have h := (div_le_iff₀ hU).mp hinf
  change L * (∫ ω, mse P u (fit ω) ∂μ) ≤ S + U * (⨅ i, mse P u i) + 2 * (∫ ω, err ω ∂μ)
  linarith only [h]

end Oracle

end DCDL31

