module
public import DCDL31.Bounds
public import Mathlib.MeasureTheory.Integral.Prod
public import Mathlib.MeasureTheory.Integral.Layercake
public import Mathlib.Analysis.SpecialFunctions.ImproperIntegrals
public import Mathlib.Probability.Moments.Variance
public import Mathlib.Tactic.FunProp
@[expose] public section
set_option autoImplicit false
noncomputable section
open MeasureTheory Set ProbabilityTheory
namespace DCDL31.Paper

variable {Y ι : Type*} [MeasurableSpace Y] {P : Measure Y} [IsProbabilityMeasure P]
    {n : ℕ} {K t : ℝ}

abbrev Sample (Y : Type*) (n : ℕ) := Fin n → Y
abbrev iid (P : Measure Y) (n : ℕ) := Measure.pi (fun _ : Fin n => P)
def avg (f : Y → ℝ) (x : Sample Y n) : ℝ := (n : ℝ)⁻¹ * ∑ j, f (x j)
def sqLoss (f : Y → ℝ) : Y → ℝ := fun y => f y ^ 2

lemma avg_meas {f : Y → ℝ} (hf : Measurable f) :
    Measurable (avg (n := n) f) := by unfold avg; fun_prop

lemma avg_mean (hn : 0 < n) {f : Y → ℝ} (hf : Integrable f P) :
    (∫ x, avg f x ∂iid P n) = ∫ y, f y ∂P := by
  have h (i : Fin n) := measurePreserving_eval (fun _ : Fin n => P) i
  unfold avg
  rw [integral_const_mul, integral_finsetSum (f := fun i (x : Sample Y n) => f (x i)) Finset.univ (fun i _ => (h i).integrable_comp_of_integrable hf)]
  have he (i : Fin n) : (∫ x, f (x i) ∂iid P n) = ∫ y, f y ∂P := by
    have hm : AEStronglyMeasurable f (Measure.map (Function.eval i) (iid P n)) := by
      rw [(h i).map_eq]; exact hf.aestronglyMeasurable
    exact (integral_map (h i).measurable.aemeasurable hm).symm.trans (by rw [(h i).map_eq])
  simp_rw [he]
  simp [hn.ne']

lemma avg_lp {f : Y → ℝ} (hf : MemLp f 2 P) : MemLp (avg (n := n) f) 2 (iid P n) := by
  apply MemLp.const_mul
  exact memLp_finsetSum _ (fun i _ =>
    hf.comp_measurePreserving (measurePreserving_eval (fun _ : Fin n => P) i))

lemma avg_variance (hn : 0 < n) {f : Y → ℝ} (hf : MemLp f 2 P) :
    variance (avg f) (iid P n) ≤ (∫ y, f y ^ 2 ∂P) / n := by
  let S : Sample Y n → ℝ := ∑ j : Fin n, fun x => f (x j)
  have he : avg (n := n) f = fun x => (n : ℝ)⁻¹ * S x := by
    ext x; simp [avg, S, Finset.sum_apply]
  have hv : variance S (iid P n) = n * variance f P := by
    unfold S
    rw [variance_sum_pi (μ := fun _ : Fin n => P) (X := fun _ => f) (fun _ => hf)]
    simp
  rw [he, variance_const_mul, hv]
  have hnr : (0 : ℝ) < n := by exact_mod_cast hn
  calc
    _ = variance f P / n := by field_simp
    _ ≤ _ := div_le_div_of_nonneg_right (variance_le_expectation_sq hf.aestronglyMeasurable) hnr.le

/-- Compare probabilities by integrating the sections of a product event.
Only a pointwise witness is needed, so no measurable argmax is used. -/
lemma sections {A : Set Y} {D : Set (Y × Y)} {c : ℝ}
    (ha : MeasurableSet A) (hd : MeasurableSet D)
    (h : ∀ x ∈ A, c ≤ P.real (Prod.mk x ⁻¹' D)) :
    c * P.real A ≤ (P.prod P).real D := by
  have hi : Integrable (D.indicator (1 : Y × Y → ℝ)) (P.prod P) :=
    (integrable_const _).indicator hd
  rw [← integral_indicator_one ha, ← integral_indicator_one hd, ← integral_const_mul,
      integral_prod _ hi]
  apply integral_mono (((integrable_const _).indicator ha).const_mul _) hi.integral_prod_left
  intro x
  change c * A.indicator (1 : Y → ℝ) x ≤
    ∫ y, (Prod.mk x ⁻¹' D).indicator (1 : Y → ℝ) y ∂P
  have hsec : MeasurableSet (Prod.mk x ⁻¹' D) := hd.preimage (measurable_const.prodMk measurable_id)
  rw [integral_indicator_one hsec]
  by_cases hx : x ∈ A
  · simpa [hx] using h x hx
  · simp [hx, measureReal_nonneg]

def initial (P : Measure Y) (f : ι → Y → ℝ) (n : ℕ) (t : ℝ) : Set (Sample Y n) :=
  {x | ∃ i, t < (∫ y, f i y ∂P) - 2 * avg (f i) x}

def ghost (P : Measure Y) (f : ι → Y → ℝ) (n : ℕ) (t : ℝ) :
    Set (Sample Y n × Sample Y n) :=
  {z | ∃ i, (t + ∫ y, f i y ∂P) / 4 < avg (f i) z.2 - avg (f i) z.1}

lemma meas_ex [Countable ι] {p : ι → Y → Prop} (h : ∀ i, MeasurableSet {y | p i y}) :
    MeasurableSet {y | ∃ i, p i y} := by
  rw [show {y | ∃ i, p i y} = ⋃ i, {y | p i y} by ext; simp]
  exact MeasurableSet.iUnion h

lemma good_copy (hn : 0 < n) (hK : 0 < K) (ht : 0 < t) (hnt : 64*K ≤ n*t)
    {f : Y → ℝ} (hf : MemLp f 2 P) (hm : Measurable f)
    (hb : (∫ y, f y ^ 2 ∂P) ≤ 2*K*(∫ y, f y ∂P)) :
    (7:ℝ)/8 ≤ (iid P n).real {x | (∫ y, f y ∂P) - avg f x ≤ (t + ∫ y, f y ∂P)/4} := by
  let r := ∫ y, f y ∂P
  have hr : 0 ≤ r := nonneg_of_mul_nonneg_right
    ((integral_nonneg (fun y => sq_nonneg (f y))).trans hb) (by positivity : 0 < 2*K)
  have hn' : (0:ℝ) < n := by exact_mod_cast hn
  let c := (t+r)/4
  have hc : 0 < c := by unfold c; positivity
  have hv : variance (avg f) (iid P n) / c^2 ≤ 1/8 := by
    refine le_trans (div_le_div_of_nonneg_right ((avg_variance hn hf).trans
      (div_le_div_of_nonneg_right hb hn'.le)) (sq_nonneg _)) ?_
    rw [div_le_iff₀ (sq_pos_of_pos hc), div_le_iff₀ hn']
    change 2*K*r ≤ _
    unfold c
    linarith only [mul_le_mul_of_nonneg_right hnt hr, mul_nonneg hn'.le (sq_nonneg (t-r))]
  have hcheb := meas_ge_le_variance_div_sq (avg_lp (n := n) hf) hc
  rw [avg_mean hn (hf.integrable (by norm_num))] at hcheb
  let A := {x : Sample Y n | r - avg f x ≤ c}
  have hA : MeasurableSet A := measurableSet_le (measurable_const.sub (avg_meas hm)) measurable_const
  have hx : (iid P n).real Aᶜ ≤ 1/8 := by
    have sub : Aᶜ ⊆ {x : Sample Y n | c ≤ |avg f x - r|} := by
      intro x hx
      change ¬ r - avg f x ≤ c at hx
      exact le_trans (by linarith : c ≤ -(avg f x - r)) (neg_le_abs _)
    refine (measureReal_mono sub).trans ?_
    rw [measureReal_def]
    exact (ENNReal.toReal_mono ENNReal.ofReal_ne_top hcheb).trans
      (by rw [ENNReal.toReal_ofReal (div_nonneg (variance_nonneg _ _) (sq_nonneg _))]; exact hv)
  rw [probReal_compl_eq_one_sub hA] at hx
  change 7/8 ≤ (iid P n).real A
  linarith

/-- obligation: LEM-31-L2
(A1.2) on the actual product sample space for a countable loss class. -/
theorem L2 [Countable ι] (hn : 0 < n) (hK : 0 < K) (ht : 0 < t) (hnt : 64*K ≤ n*t)
    {f : ι → Y → ℝ} (hm : ∀ i, Measurable (f i)) (hf : ∀ i, MemLp (f i) 2 P)
    (hb : ∀ i, (∫ y, f i y ^ 2 ∂P) ≤ 2*K*(∫ y, f i y ∂P)) :
    (iid P n).real (initial P f n t) ≤ 8/7 *
      ((iid P n).prod (iid P n)).real (ghost P f n t) := by
  have ha : MeasurableSet (initial P f n t) :=
    meas_ex fun i => measurableSet_lt measurable_const
      (measurable_const.sub (measurable_const.mul (avg_meas (hm i))))
  have hd : MeasurableSet (ghost P f n t) :=
    meas_ex fun i => measurableSet_lt measurable_const
      (((avg_meas (hm i)).comp measurable_snd).sub ((avg_meas (hm i)).comp measurable_fst))
  suffices 7/8 * (iid P n).real (initial P f n t) ≤
      ((iid P n).prod (iid P n)).real (ghost P f n t) by linarith
  apply sections ha hd
  rintro x ⟨i, hi⟩
  refine (good_copy hn hK ht hnt (hf i) (hm i) (hb i)).trans (measureReal_mono ?_)
  intro y hy
  refine ⟨i, ?_⟩
  simp only [mem_ofPred_eq] at hy
  dsimp
  linarith

end DCDL31.Paper

