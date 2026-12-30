module
public import DCDL31.Ghost

@[expose] public section
set_option autoImplicit false
noncomputable section
open MeasureTheory Set ProbabilityTheory
namespace DCDL31.Paper

variable {Y ι : Type*} [MeasurableSpace Y] {P : Measure Y} [IsProbabilityMeasure P]
    {n : ℕ} {K t : ℝ} {f : ι → Y → ℝ}

/-- An internal empirical L¹ cover. The centers may depend on the sample. -/
def Cover (f : ι → Y → ℝ) (x : Sample Y n) (r : ℝ) (m : ℕ) : Prop :=
  ∃ a : Fin m → ι, ∀ i, ∃ j, avg (fun y => |f i y - f (a j) y|) x ≤ r

def relativeEvent (P : Measure Y) (g : ι → Y → ℝ) (n : ℕ) (a : ℝ) : Set (Sample Y n) :=
  {x | ∃ i, (a + avg (g i) x + (∫ y, g i y ∂P))/2 <
    avg (g i) x - (∫ y, g i y ∂P)}

/-- External input: Györfi et al. (2002), Thm 11.6 at relative threshold 1/2.
Any integrable upper bound on internal cover sizes suffices. The denominator
is positive, so relative exceedance is written after cross multiplication. -/
def Gyorfi116 (P : Measure Y) (ι : Type*) (n : ℕ) : Prop :=
  ∀ (g : ι → Y → ℝ) (b a : ℝ) (m : Sample Y n → ℕ),
    (∀ i, Measurable (g i)) → (∀ i y, g i y ∈ Icc 0 b) → 1 ≤ b → 0 < a →
    Integrable (fun x => (m x : ℝ)) (iid P n) →
    (∀ x, Cover g x (a/10) (m x)) →
    (iid P n).real (relativeEvent P g n a) ≤
      4 * (∫ x, (m x : ℝ) ∂iid P n) * Real.exp (-(3*a*n)/(160*b))

lemma sq_diff {a b : ℝ} (ha : |a| ≤ K) (hb : |b| ≤ K) :
    |a^2 - b^2| ≤ 2*K*|a-b| := by
  rw [sq_sub_sq, abs_mul]
  exact mul_le_mul_of_nonneg_right ((abs_add_le a b).trans
    ((add_le_add ha hb).trans_eq (two_mul K).symm)) (abs_nonneg _)

omit [MeasurableSpace Y] in
lemma square_cover {x : Sample Y n} {m : ℕ} (hK : 0 < K)
    (h : ∀ i y, |f i y| ≤ K) (hc : Cover f x (t/20) m) :
    Cover (fun i => sqLoss (f i)) x (K*t/10) m := by
  obtain ⟨a, ha⟩ := hc
  refine ⟨a, fun i => ?_⟩
  obtain ⟨j, hj⟩ := ha i
  refine ⟨j, ?_⟩
  unfold avg at *
  unfold sqLoss
  refine (mul_le_mul_of_nonneg_left (Finset.sum_le_sum (s := Finset.univ)
    (fun k _ => sq_diff (h i (x k)) (h (a j) (x k)))) (by positivity : 0 ≤ (n:ℝ)⁻¹)).trans ?_
  rw [← Finset.mul_sum]
  linarith only [mul_le_mul_of_nonneg_left hj (by positivity : 0 ≤ 2*K)]

def paired (f : ι → Y → ℝ) (n : ℕ) (K t : ℝ) : Set (Sample Y n × Sample Y n) :=
  {z | ∃ i, 5*t/24 + (avg (sqLoss (f i)) z.1 + avg (sqLoss (f i)) z.2)/(48*K)
    < avg (f i) z.2 - avg (f i) z.1}

lemma paired_meas [Countable ι] (hm : ∀ i, Measurable (f i)) :
    MeasurableSet (paired f n K t) := by
  apply meas_ex
  intro i
  have h := avg_meas (n := n) (hf := hm i)
  have h₂ := avg_meas (n := n) (f := sqLoss (f i)) ((hm i).pow_const 2)
  exact measurableSet_lt (measurable_const.add
    (((h₂.comp measurable_fst).add (h₂.comp measurable_snd)).div_const _))
    ((h.comp measurable_snd).sub (h.comp measurable_fst))

lemma paired_arithmetic {r v a b d : ℝ} (hK : 0 < K)
    (hb : v ≤ 2*K*r) (ha : a-v ≤ (K*t+a+v)/2)
    (hb' : b-v ≤ (K*t+b+v)/2) (hd : (t+r)/4 < d) :
    5*t/24 + (a+b)/(48*K) < d := by
  rw [← lt_sub_iff_add_lt', div_lt_iff₀ (by positivity : 0 < 48*K)]
  linarith only [ha,hb',hb,mul_lt_mul_of_pos_left hd hK]

/-- obligation: LEM-31-L3
(A1.3) with an integrable size for the internal empirical cover. -/
theorem L3 [Countable ι] (hK : 1 ≤ K) (ht : 0 < t)
    (hm : ∀ i, Measurable (f i)) (henv : ∀ i y, |f i y| ≤ K)
    (hb : ∀ i, (∫ y, f i y ^ 2 ∂P) ≤ 2*K*(∫ y, f i y ∂P))
    (gy : Gyorfi116 P ι n) {m : Sample Y n → ℕ}
    (hint : Integrable (fun x => (m x : ℝ)) (iid P n))
    (hcov : ∀ x, Cover f x (t/20) (m x)) :
    ((iid P n).prod (iid P n)).real (ghost P f n t) ≤
      ((iid P n).prod (iid P n)).real (paired f n K t) +
      8 * (∫ x, (m x : ℝ) ∂iid P n) * Real.exp (-(3*n*t)/(160*K)) := by
  have hK' : 0 < K := by linarith
  let g := fun i => sqLoss (f i)
  let B := relativeEvent P g n (K*t)
  let μ := iid P n
  have mg (i) : Measurable (g i) := (hm i).pow_const 2
  have mb : MeasurableSet B := by
    apply meas_ex
    intro i
    have hh := avg_meas (n := n) (mg i)
    exact measurableSet_lt (((measurable_const.add hh).add measurable_const).div_const _)
      (hh.sub measurable_const)
  have hsq (i y) : g i y ∈ Icc 0 (K^2) := by
    refine ⟨sq_nonneg _, ?_⟩
    simpa only [g, sqLoss, sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (henv i y) 2
  have hr := gy g (K^2) (K*t) m mg hsq (by nlinarith) (by positivity) hint
    (fun x => square_cover hK' henv (hcov x))
  rw [show -(3*(K*t)*↑n)/(160*K^2) = -(3*↑n*t)/(160*K) by field_simp] at hr
  have sub : ghost P f n t ⊆ paired f n K t ∪ (Prod.fst ⁻¹' B ∪ Prod.snd ⁻¹' B) := by
    rintro ⟨x,y⟩ ⟨i,hi⟩
    by_cases hx : x ∈ B
    · exact Or.inr (Or.inl hx)
    by_cases hy : y ∈ B
    · exact Or.inr (Or.inr hy)
    exact Or.inl ⟨i, paired_arithmetic hK' (hb i)
      (le_of_not_gt fun h => hx ⟨i,h⟩) (le_of_not_gt fun h => hy ⟨i,h⟩) hi⟩
  have e₁ : (μ.prod μ).real (Prod.fst ⁻¹' B) = μ.real B :=
    measurePreserving_fst.measureReal_preimage mb.nullMeasurableSet
  have e₂ : (μ.prod μ).real (Prod.snd ⁻¹' B) = μ.real B :=
    measurePreserving_snd.measureReal_preimage mb.nullMeasurableSet
  refine (measureReal_mono sub).trans ((measureReal_union_le _ _).trans
    (add_le_add le_rfl ((measureReal_union_le _ _).trans ?_)))
  rw [e₁,e₂]
  change μ.real B ≤ _ at hr
  linarith

end DCDL31.Paper

