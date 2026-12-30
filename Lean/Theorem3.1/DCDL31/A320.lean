module
public import DCDL31.Dense

@[expose] public section
set_option autoImplicit false
noncomputable section
open MeasureTheory Set Filter DCDL31.Endpoint
open scoped Topology
namespace DCDL31.Paper

variable {Z ι : Type*} [MeasurableSpace Z] {P : Measure (ℝ × Z)} [IsProbabilityMeasure P]
    {ν : Measure Z} [IsProbabilityMeasure ν] {n : ℕ} {B α V S D C : ℝ}
    {h : ι → Z → ℝ → ℝ} {h₀ : Z → ℝ → ℝ}
    {fit : Sample (ℝ × Z) n → Z → ℝ → ℝ}

def rateConst (B α : ℝ) := 384 * Kγ B α * entropyConst B α

lemma Kγ_ge (hB : 1 ≤ B) (ha : 0 < α) : 1 ≤ Kγ B α := by
  have hp : 0 < B := by linarith
  unfold Kγ Hγ
  exact le_add_of_nonneg_right (by positivity)

/-- obligation: THM-31-A320-CENTERED
First inequality in (A3.20), for the empirical excess-loss offset.
V is the pseudodimension upper bound including the additive 2 on S19. -/
theorem A320_centered [Countable ι]
    (hn : 0 < n) (hB : 1 ≤ B) (ha : 0 < α) (hV : 1 ≤ V)
    (law : JointLaw P ν h₀) (henv : ∀ i z, Envelope (h i z) B α)
    (htrue : ∀ z, Envelope (h₀ z) B α) (hm : ∀ i, Measurable (loss (h i) h₀))
    (hdense : ∀ x, ∃ a : ℕ → ι, ∀ z, ∀ s ∈ Icc (0:ℝ) 1,
      Tendsto (fun k => h (a k) z s) atTop (𝓝 (fit x z s)))
    (hint : Integrable (offset P h₀ fit) (iid P n))
    (gy11 : Gyorfi116 P ι n) (gy9 : Gyorfi94 h B α V n) :
    (∫ x, offset P h₀ fit x ∂iid P n) ≤ rateConst B α * V * Real.log (Real.exp 1*n)/n := by
  have hK := Kγ_ge hB ha
  have he (i : ι) (y : ℝ × Z) : |loss (h i) h₀ y| ≤ Kγ B α :=
    (excess_bound (henv i y.2) (htrue y.2) (time_mem _)).trans
      (le_add_of_nonneg_left zero_le_one)
  have hb := fun i => loss_moment law (henv i) htrue (hm i)
  have hz : Nonempty Z := nonempty_of_isProbabilityMeasure ν
  obtain ⟨m,hm',hc,hl⟩ := loss_entropy (h₀ := h₀) hn hB ha hV henv gy9 (Classical.choice hz)
  have hst := stochastic hn hK hm' hm he hb gy11 hc hint (dense_witness henv htrue hm hdense)
  refine hst.trans ((mul_le_mul_of_nonneg_left hl
    (by have hk : 0 < Kγ B α := by linarith
        positivity : 0 ≤ 384*Kγ B α/(n:ℝ))).trans_eq ?_)
  unfold rateConst
  ring

/-- The uncentered quantity on S14–15 with base loss l₀ and L = P l.
Writing l = l₀ + γ, this is L(fit) - 2 Lₙ(fit) + L(g₀). -/
def rawDeviation (P : Measure (ℝ × Z)) (h₀ : Z → ℝ → ℝ)
    (fit : Sample (ℝ × Z) n → Z → ℝ → ℝ) (base : ℝ × Z → ℝ) (x : Sample (ℝ × Z) n) :=
  ((∫ y, lossDiff (fit x) h₀ y ∂P) + (∫ y, base y ∂P)) -
    2 * (avg (lossDiff (fit x) h₀) x + avg base x) + (∫ y, base y ∂P)

omit [IsProbabilityMeasure ν] in
lemma recenter (hn : 0 < n) (law : JointLaw P ν h₀)
    (hint : Integrable (offset P h₀ fit) (iid P n))
    {base : ℝ × Z → ℝ} (hbase : Integrable base P) :
    (∫ x, rawDeviation P h₀ fit base x ∂iid P n) =
      ∫ x, offset P h₀ fit x ∂iid P n := by
  have he : ∀ᵐ x ∂iid P n, ∀ i : Fin n, (x i).1 ∈ Icc (0:ℝ) 1 :=
    ae_all_iff.mpr fun i =>
      (measurePreserving_eval (fun _ : Fin n => P) i).quasiMeasurePreserving.ae law.support
  have hb : Integrable (avg base) (iid P n) := by
    unfold avg
    exact (integrable_finsetSum (f := fun i (x : Sample (ℝ × Z) n) => base (x i)) _
      fun i _ => (measurePreserving_eval (fun _ : Fin n => P) i).integrable_comp_of_integrable
        hbase).const_mul _
  have hq : rawDeviation P h₀ fit base =ᵐ[iid P n]
      fun x => offset P h₀ fit x + 2 * ((∫ y, base y ∂P) - avg base x) := by
    apply he.mono
    intro x hx
    have hEq : avg (loss (fit x) h₀) x = avg (lossDiff (fit x) h₀) x := by
      unfold avg
      congr 1
      apply Finset.sum_congr rfl
      intro i _
      simp only [loss,time,min_eq_right (hx i).2,max_eq_right (hx i).1,lossDiff]
    simp only [rawDeviation, offset]
    rw [hEq,integral_congr_ae (loss_ae law (fit x))]
    ring
  have hd : Integrable (fun x => 2 * ((∫ y, base y ∂P) - avg base x)) (iid P n) :=
    ((integrable_const _).sub hb).const_mul _
  rw [integral_congr_ae hq, integral_add hint hd, integral_const_mul,
    integral_sub (integrable_const _) hb, integral_const,probReal_univ,one_smul,
    avg_mean hn hbase]
  ring

/-- obligation: THM-31-A320
Both inequalities in (A3.20). External inputs are explicit arguments,
including the Bartlett et al. network bound hPdim. No ghost, MGF,
loss-cover or stochastic bound is assumed. -/
theorem A320 [Countable ι]
    (hn : 0 < n) (hB : 1 ≤ B) (ha : 0 < α) (hV : 1 ≤ V)
    (law : JointLaw P ν h₀) (henv : ∀ i z, Envelope (h i z) B α)
    (htrue : ∀ z, Envelope (h₀ z) B α) (hm : ∀ i, Measurable (loss (h i) h₀))
    (hdense : ∀ x, ∃ a : ℕ → ι, ∀ z, ∀ s ∈ Icc (0:ℝ) 1,
      Tendsto (fun k => h (a k) z s) atTop (𝓝 (fit x z s)))
    (hint : Integrable (offset P h₀ fit) (iid P n))
    {base : ℝ × Z → ℝ} (hbase : Integrable base P)
    (gy11 : Gyorfi116 P ι n) (gy9 : Gyorfi94 h B α V n)
    (hPdim : V ≤ C*S*D*Real.log (2*S)) :
    (∫ x, rawDeviation P h₀ fit base x ∂iid P n) ≤
      rateConst B α * V * Real.log (Real.exp 1*n)/n ∧
    rateConst B α * V * Real.log (Real.exp 1*n)/n ≤
      (rateConst B α*C)*S*D*Real.log (2*S)*Real.log (Real.exp 1*n)/n := by
  constructor
  · rw [recenter hn law hint hbase]
    exact A320_centered hn hB ha hV law henv htrue hm hdense hint gy11 gy9
  · have hr : 0 ≤ rateConst B α := by
      have hk := Kγ_ge hB ha
      have hh := entropyConst_pos hB ha
      unfold rateConst
      exact mul_nonneg (mul_nonneg (by norm_num) (by linarith)) hh.le
    have he : 0 ≤ Real.log (Real.exp 1*n) :=
      Real.log_nonneg (one_le_mul_of_one_le_of_one_le (Real.one_le_exp_iff.mpr zero_le_one)
        (by exact_mod_cast hn))
    exact (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left hPdim hr) he) (Nat.cast_nonneg n)).trans_eq (by ring)

end DCDL31.Paper

