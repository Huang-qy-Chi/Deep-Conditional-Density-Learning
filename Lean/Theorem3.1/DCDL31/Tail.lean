module
public import DCDL31.Swap

@[expose] public section
set_option autoImplicit false
noncomputable section
open MeasureTheory Set ProbabilityTheory
namespace DCDL31.Paper

variable {Y ι : Type*} [MeasurableSpace Y] {P : Measure Y} [IsProbabilityMeasure P]
    {n : ℕ} {K t : ℝ} {f : ι → Y → ℝ}

omit [MeasurableSpace Y] in
lemma Cover.mono {x : Sample Y n} {r s : ℝ} {m : ℕ} (h : Cover f x r m)
    (hrs : r ≤ s) : Cover f x s m := by
  obtain ⟨a,ha⟩ := h
  exact ⟨a, fun i => (ha i).imp fun _ hj => hj.trans hrs⟩

lemma upper_tail [Countable ι] {m : ℕ} (hn : 0 < n) (hK : 1 ≤ K)
    (ht : 0 < t) (hnt : 64*K ≤ n*t)
    (hm : ∀ i, Measurable (f i)) (henv : ∀ i y, |f i y| ≤ K)
    (hb : ∀ i, (∫ y, f i y ^ 2 ∂P) ≤ 2*K*(∫ y, f i y ∂P))
    (gy : Gyorfi116 P ι n)
    (hc : ∀ x : Sample Y n, Cover f x (1/n) m) :
    (iid P n).real (initial P f n t) ≤ 14*m*Real.exp (-(n*t)/(384*K)) := by
  have hk : 0 < K := by linarith
  have hn' : (0:ℝ) < n := by exact_mod_cast hn
  have hp (i) : MemLp (f i) 2 P :=
    MemLp.of_bound (hm i).aestronglyMeasurable K
      (ae_of_all _ (fun y => by simpa using henv i y))
  have hr : 1/(n:ℝ) ≤ t/26 := by rw [div_le_iff₀ hn']; linarith
  have hl := L3 hK ht hm henv hb gy (m := fun _ => m) (integrable_const _)
    (fun x => (hc x).mono (by linarith))
  rw [integral_const,probReal_univ,one_smul] at hl
  have hs := A319 (P := P) hn hk ht hm henv (fun x => (hc x).mono hr)
  have he : Real.exp (-(3*n*t)/(160*K)) ≤ Real.exp (-(n*t)/(384*K)) := by
    apply Real.exp_monotone
    field_simp
    linarith [mul_pos hn' ht]
  have hh := mul_le_mul_of_nonneg_left he (by positivity : 0 ≤ 8*(m:ℝ))
  have hz : 0 ≤ (m:ℝ)*Real.exp (-(n*t)/(384*K)) := by positivity
  linarith only [L2 hn hk ht hnt hm hp hb, hl, hs, hh, hz]

/-- Integrate the excess above a cutoff using the strict layer-cake formula. -/
lemma tail_integral {X : Y → ℝ} {a b : ℝ} (hint : Integrable X P) (hb : 0 < b)
    (h : ∀ u : ℝ, 0 < u → P.real {x | a+u < X x} ≤ Real.exp (-b*u)) :
    (∫ x, X x ∂P) ≤ a + 1/b := by
  let G := fun x => max (X x - a) 0
  have hi : Integrable G P := (hint.sub (integrable_const _)).sup (integrable_const _)
  have h0 : 0 ≤ᵐ[P] G := ae_of_all _ fun x => le_max_right _ _
  have h1 : (∫ x, G x ∂P) ≤ 1/b := by
    rw [hi.integral_eq_integral_meas_lt h0]
    calc
      _ ≤ ∫ u in Ioi (0:ℝ), Real.exp (-b*u) := by
        apply integral_mono_of_nonneg (ae_of_all _ fun _ => measureReal_nonneg)
          (integrableOn_exp_mul_Ioi (neg_neg_of_pos hb) 0)
        apply ae_restrict_of_forall_mem measurableSet_Ioi
        intro u hu
        have hu' : 0 < u := hu
        refine (measureReal_mono ?_).trans (h u hu')
        intro x hx
        have hx' : u < max (X x - a) 0 := hx
        exact (by linarith [(lt_max_iff.mp hx').resolve_right (not_lt.mpr hu'.le)] : a+u < X x)
      _ = 1/b := by rw [integral_exp_mul_Ioi (neg_neg_of_pos hb)]; simp
  have h2 := integral_mono (hint.sub (integrable_const a)) hi
    (fun x => le_max_left (X x - a) (0:ℝ))
  simp only [Pi.sub_apply] at h2
  rw [integral_sub hint (integrable_const _), integral_const, probReal_univ, one_smul] at h2
  linarith

/-- obligation: LEM-31-TAIL
PDF S19. Only the cover at 1/n is required, since the integral below
the cutoff is bounded directly. X can come from outside the countable class
provided that strict exceedances are witnessed in it. -/
theorem stochastic [Countable ι] {m : ℕ} (hn : 0 < n) (hK : 1 ≤ K) (hm' : 0 < m)
    (hm : ∀ i, Measurable (f i)) (henv : ∀ i y, |f i y| ≤ K)
    (hb : ∀ i, (∫ y, f i y ^ 2 ∂P) ≤ 2*K*(∫ y, f i y ∂P))
    (gy : Gyorfi116 P ι n) (hc : ∀ x : Sample Y n, Cover f x (1/n) m)
    {X : Sample Y n → ℝ} (hint : Integrable X (iid P n))
    (hw : ∀ t : ℝ, {x | t < X x} ⊆ initial P f n t) :
    (∫ x, X x ∂iid P n) ≤ 384*K/n*(1 + Real.log (14*m)) := by
  have hk : 0 < K := by linarith
  have hn' : (0:ℝ) < n := by exact_mod_cast hn
  have hm1 : (1:ℝ) ≤ m := by exact_mod_cast hm'
  let b := (n:ℝ)/(384*K)
  let a := Real.log (14*m)/b
  have hbp : 0 < b := by unfold b; positivity
  have hlog : 1/2 ≤ Real.log (14*m) := by
    have hx := Real.log_le_sub_one_of_pos (by positivity : 0 < (14*(m:ℝ))⁻¹)
    rw [Real.log_inv] at hx
    have hl : (14*(m:ℝ))⁻¹ ≤ 1/2 := by
      rw [inv_eq_one_div, div_le_div_iff₀ (by positivity) (by norm_num)]
      linarith
    linarith
  have ha : n*a = 384*K*Real.log (14*m) := by unfold a b; field_simp
  have hh : (∫ x, X x ∂iid P n) ≤ a + 1/b := by
    apply tail_integral hint hbp
    intro u hu
    have hnt : 64*K ≤ n*(a+u) := by
      linarith only [ha, mul_le_mul_of_nonneg_left hlog hk.le, mul_pos hn' hu, hk]
    have ht : 0 < a+u := pos_of_mul_pos_right (by linarith : 0 < n*(a+u)) hn'.le
    refine (measureReal_mono (hw _)).trans
      ((upper_tail hn hK ht hnt hm henv hb gy hc).trans_eq ?_)
    rw [← Real.exp_log (by positivity : 0 < 14*(m:ℝ)), ← Real.exp_add]
    congr 1
    unfold a b
    field_simp
    ring
  exact hh.trans_eq (by unfold a b; field_simp; ring)

end DCDL31.Paper

