module
public import DCDL31.Signs

@[expose] public section
set_option autoImplicit false
noncomputable section
open MeasureTheory Set ProbabilityTheory
namespace DCDL31.Paper

variable {Y ι : Type*} [MeasurableSpace Y] {P : Measure Y} [IsProbabilityMeasure P]
    {n : ℕ} {K t : ℝ} {f : ι → Y → ℝ}

omit [MeasurableSpace Y] in
lemma split_pair (hn : 0 < n) {z : Sample Y n × Sample Y n} {σ : Signs n}
    (h : swapBy σ z ∈ paired f n K t) :
    (∃ i, n*(5*t/48) < total K true σ (f i) z.1) ∨
    (∃ i, n*(5*t/48) < total K false σ (f i) z.2) := by
  obtain ⟨i, hi⟩ := h
  have he : (n:ℝ)⁻¹ * (total K true σ (f i) z.1 + total K false σ (f i) z.2) =
      avg (f i) (swapBy σ z).2 - avg (f i) (swapBy σ z).1 -
      (avg (sqLoss (f i)) (swapBy σ z).1 + avg (sqLoss (f i)) (swapBy σ z).2)/(48*K) := by
    unfold avg total sqLoss
    rw [← mul_add, mul_div_assoc, ← mul_sub, ← mul_sub, ← Finset.sum_add_distrib,
      ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib, Finset.sum_div, ← Finset.sum_sub_distrib]
    congr 1
    apply Finset.sum_congr rfl
    intro j _
    cases hσ : σ j <;> simp [swapBy, score, hσ] <;> ring
  have hn' : (0:ℝ) < n := by exact_mod_cast hn
  have hsum : 5*t/24 < (n:ℝ)⁻¹ *
      (total K true σ (f i) z.1 + total K false σ (f i) z.2) := by rw [he]; linarith
  rw [lt_inv_mul_iff₀ hn'] at hsum
  by_cases hx : n*(5*t/48) < total K true σ (f i) z.1
  · exact Or.inl ⟨i,hx⟩
  · exact Or.inr ⟨i,by linarith⟩

omit [MeasurableSpace Y] in
lemma fixed_pair {m : ℕ} (hn : 0 < n) (hK : 0 < K) (ht : 0 < t)
    (henv : ∀ i y, |f i y| ≤ K) (hc : ∀ x : Sample Y n, Cover f x (t/26) m)
    (z : Sample Y n × Sample Y n) :
    (∑ σ : Signs n, (paired f n K t).indicator (1 : Sample Y n × Sample Y n → ℝ) (swapBy σ z)) ≤
      2^n * (2*m*Real.exp (-(n*t)/(384*K))) := by
  obtain ⟨a,ha⟩ := hc z.1
  obtain ⟨b,hb⟩ := hc z.2
  calc
    _ ≤ ∑ σ : Signs n, (weight f a K t true z.1 σ + weight f b K t false z.2 σ) := by
      apply Finset.sum_le_sum
      intro σ _
      have h₁ : 0 ≤ weight f a K t true z.1 σ := Finset.sum_nonneg fun _ _ => by positivity
      have h₂ : 0 ≤ weight f b K t false z.2 σ := Finset.sum_nonneg fun _ _ => by positivity
      by_cases hs : swapBy σ z ∈ paired f n K t
      · rw [indicator_of_mem hs, Pi.one_apply]
        rcases split_pair hn hs with ⟨i,hi⟩ | ⟨i,hi⟩
        · exact (weight_one hn hK ht henv ha hi).trans (le_add_of_nonneg_right h₂)
        · exact (weight_one hn hK ht henv hb hi).trans (le_add_of_nonneg_left h₁)
      · rw [indicator_of_notMem hs]; exact add_nonneg h₁ h₂
    _ ≤ _ := by
      rw [Finset.sum_add_distrib]
      exact (add_le_add (weight_sum a hK true z.1) (weight_sum b hK false z.2)).trans_eq (by ring)

/-- obligation: LEM-31-A319
(A3.19). The two signed one-sided events suffice, saving a factor of two.
The covers are chosen only inside the deterministic sum over sign vectors. -/
theorem A319 [Countable ι] {m : ℕ} (hn : 0 < n) (hK : 0 < K) (ht : 0 < t)
    (hm : ∀ i, Measurable (f i)) (henv : ∀ i y, |f i y| ≤ K)
    (hc : ∀ x : Sample Y n, Cover f x (t/26) m) :
    ((iid P n).prod (iid P n)).real (paired f n K t) ≤
      2*m*Real.exp (-(n*t)/(384*K)) := by
  let μ := (iid P n).prod (iid P n)
  let D := paired f n K t
  let F := fun (σ : Signs n) z => D.indicator (1 : Sample Y n × Sample Y n → ℝ) (swapBy σ z)
  have hd : MeasurableSet D := paired_meas hm
  have hi (σ) : Integrable (F σ) μ :=
    (swap_law P σ).integrable_comp_of_integrable ((integrable_const (1:ℝ)).indicator hd)
  have he (σ) : (∫ z, F σ z ∂μ) = μ.real D := by
    have hmeas := hd.preimage (swap_law P σ).measurable
    exact (integral_indicator_one (μ := μ) hmeas).trans
      ((swap_law P σ).measureReal_preimage hd.nullMeasurableSet)
  have h := integral_mono (μ := μ) (f := fun z => ∑ σ, F σ z)
    (integrable_finsetSum _ (fun σ _ => hi σ)) (integrable_const _)
    (fixed_pair hn hK ht henv hc)
  rw [integral_finsetSum _ (fun σ _ => hi σ), integral_const, probReal_univ, one_smul] at h
  simp only [he, Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_bool,
    Fintype.card_fin, nsmul_eq_mul, Nat.cast_pow, Nat.cast_ofNat] at h
  exact le_of_mul_le_mul_left h (by positivity : (0:ℝ) < 2^n)

end DCDL31.Paper

