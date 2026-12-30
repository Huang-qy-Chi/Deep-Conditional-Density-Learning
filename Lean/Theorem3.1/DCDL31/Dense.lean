module
public import DCDL31.Entropy

@[expose] public section
set_option autoImplicit false
noncomputable section
open MeasureTheory Set Filter DCDL31.Endpoint
open scoped Topology
namespace DCDL31.Paper

variable {B α : ℝ} {Z ι : Type*} {n : ℕ}

def Hγ (B α : ℝ) := 2*B*(1+Real.exp B/α)
def Kγ (B α : ℝ) := 1 + Hγ B α

lemma J_limit {g : ℕ → ℝ → ℝ} {h : ℝ → ℝ} {t : ℝ}
    (hg : ∀ k, Envelope (g k) B α) (ht : t ∈ Icc (0:ℝ) 1)
    (hp : ∀ s ∈ Icc (0:ℝ) 1, Tendsto (fun k => g k s) atTop (𝓝 (h s))) :
    Tendsto (fun k => J (g k) t) atTop (𝓝 (J h t)) := by
  have hi : IntervalIntegrable (majorant B α) volume 0 1 := by
    have he : IntervalIntegrable (fun s : ℝ => s ^ (α - 1)) volume 0 1 :=
      intervalIntegral.intervalIntegrable_rpow' (by linarith [(hg 0).pos])
    have hh := (he.comp_sub_left 1).symm.const_mul (Real.exp B * B)
    rw [sub_self, sub_zero] at hh
    exact hh
  have hsub : uIcc (0:ℝ) t ⊆ uIcc (0:ℝ) 1 := by
    rw [uIcc_of_le ht.1,uIcc_of_le zero_le_one]; exact Icc_subset_Icc_right ht.2
  simp only [J,intervalIntegral.integral_of_le ht.1]
  refine tendsto_integral_of_dominated_convergence (F := fun k => kernel (g k))
    (f := kernel h) (majorant B α) (fun k =>
      ((hg k).regular.int.mono_set hsub).1.aestronglyMeasurable) (hi.mono_set hsub).1 ?_ ?_
  · intro k
    exact ae_restrict_of_forall_mem measurableSet_Ioc fun s hs =>
      (hg k).kernel_le ⟨hs.1.le, hs.2.trans ht.2⟩
  · exact ae_restrict_of_forall_mem measurableSet_Ioc fun s hs =>
      ((Real.continuous_exp.continuousAt.tendsto.comp (hp s ⟨hs.1.le,hs.2.trans ht.2⟩)).sub
        (tendsto_const_nhds (x := (1:ℝ)))).div_const (1-s)

variable [MeasurableSpace Z] {P : Measure (ℝ × Z)} [IsProbabilityMeasure P]
    {ν : Measure Z} [IsProbabilityMeasure ν]
    {h : ι → Z → ℝ → ℝ} {h₀ b : Z → ℝ → ℝ}

omit [IsProbabilityMeasure P] [IsProbabilityMeasure ν] in
lemma loss_ae (law : JointLaw P ν h₀) (a : Z → ℝ → ℝ) :
    loss a h₀ =ᵐ[P] lossDiff a h₀ := by
  apply law.support.mono
  intro y hy
  simp only [loss, time, min_eq_right hy.2, max_eq_right hy.1, lossDiff]

lemma loss_moment (law : JointLaw P ν h₀)
    (a : ∀ z, Envelope (b z) B α) (a₀ : ∀ z, Envelope (h₀ z) B α)
    (hm : Measurable (loss b h₀)) :
    (∫ y, loss b h₀ y ^ 2 ∂P) ≤ 2 * Kγ B α * (∫ y, loss b h₀ y ∂P) := by
  have he (y : ℝ × Z) : |loss b h₀ y| ≤ Hγ B α :=
    excess_bound (a y.2) (a₀ y.2) (time_mem _)
  have hp : MemLp (loss b h₀) 2 P := MemLp.of_bound hm.aestronglyMeasurable (Hγ B α)
    (ae_of_all _ fun y => by simpa only [Real.norm_eq_abs] using he y)
  have hi : Integrable (fun y => Real.exp (-loss b h₀ y)) P := by
    refine (integrable_const (Real.exp (Hγ B α))).mono' hm.neg.exp.aestronglyMeasurable ?_
    exact ae_of_all _ fun y => by
      rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
      exact Real.exp_monotone ((neg_le_abs _).trans (he y))
  apply population_bernstein (ae_of_all _ he) (hp.integrable (by norm_num))
    ((memLp_two_iff_integrable_sq hm.aestronglyMeasurable).mp hp) hi
  have heq : (fun y => Real.exp (-loss b h₀ y)) =ᵐ[P]
      fun y => Real.exp (-lossDiff b h₀ y) :=
    (loss_ae law b).mono fun _ hy => by simp only [hy]
  rw [integral_congr_ae heq, law.integrate _ (hi.congr heq)]
  simp only [lossDiff]
  calc
    _ = ∫ _ : Z, (1:ℝ) ∂ν := integral_congr_ae (ae_of_all _ fun z =>
      ratio_normalized (a z).regular (h₀ z))
    _ = 1 := by simp

/-- The signed deviation of the fitted loss in the tail argument. -/
def offset (P : Measure (ℝ × Z)) (h₀ : Z → ℝ → ℝ)
    (fit : Sample (ℝ × Z) n → Z → ℝ → ℝ) (x : Sample (ℝ × Z) n) :=
  (∫ y, loss (fit x) h₀ y ∂P) - 2*avg (loss (fit x) h₀) x

/-- obligation: LEM-31-DENSE
Pointwise approximation of regular components suffices. The path correction
converges by domination, as do the risks. A strict witness then exists. -/
theorem dense_witness (henv : ∀ i z, Envelope (h i z) B α)
    (htrue : ∀ z, Envelope (h₀ z) B α) (hm : ∀ i, Measurable (loss (h i) h₀))
    {fit : Sample (ℝ × Z) n → Z → ℝ → ℝ}
    (hdense : ∀ x, ∃ a : ℕ → ι, ∀ z, ∀ s ∈ Icc (0:ℝ) 1,
      Tendsto (fun k => h (a k) z s) atTop (𝓝 (fit x z s))) (t : ℝ) :
    {x | t < offset P h₀ fit x} ⊆ initial P (fun i => loss (h i) h₀) n t := by
  intro x hx
  obtain ⟨a,ha⟩ := hdense x
  have hl (y : ℝ × Z) : Tendsto (fun k => loss (h (a k)) h₀ y) atTop
      (𝓝 (loss (fit x) h₀ y)) :=
    ((J_limit (fun k => henv (a k) y.2) (time_mem y.1) (ha y.2)).sub
      (ha y.2 _ (time_mem y.1))).sub tendsto_const_nhds
  have hi := tendsto_integral_of_dominated_convergence (μ := P)
    (F := fun k => loss (h (a k)) h₀) (f := loss (fit x) h₀)
    (fun _ => Hγ B α) (fun k => (hm (a k)).aestronglyMeasurable) (integrable_const _)
    (fun k => ae_of_all _ fun y => by
      rw [Real.norm_eq_abs]
      exact excess_bound (henv (a k) y.2) (htrue y.2) (time_mem y.1))
    (ae_of_all _ hl)
  have he : Tendsto (fun k => avg (loss (h (a k)) h₀) x) atTop
      (𝓝 (avg (loss (fit x) h₀) x)) :=
    (tendsto_finsetSum Finset.univ (fun j _ => hl (x j))).const_mul _
  have ht := (hi.sub (he.const_mul 2)).eventually (lt_mem_nhds
    (show t < (∫ y, loss (fit x) h₀ y ∂P) - 2*avg (loss (fit x) h₀) x from hx))
  obtain ⟨k,hk⟩ := ht.exists
  exact ⟨a k, hk⟩

end DCDL31.Paper

