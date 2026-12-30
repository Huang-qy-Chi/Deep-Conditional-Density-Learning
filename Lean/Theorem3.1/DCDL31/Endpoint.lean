module

public import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
public import Mathlib.Analysis.SpecialFunctions.Integrability.Basic
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
public import DCDL31.Core
@[expose] public section
set_option autoImplicit false
noncomputable section
open MeasureTheory Set Filter
open scoped Topology
namespace DCDL31

/- The endpoint model is written in the coordinate t = r/M, at fixed z.
The density below is with respect to dt. The density for dr has another factor 1/M. -/
namespace Endpoint

def kernel (h : ℝ → ℝ) (t : ℝ) := (Real.exp (h t) - 1) / (1 - t)
def J (h : ℝ → ℝ) (t : ℝ) : ℝ := ∫ s in (0 : ℝ)..t, kernel h s
def survival (h : ℝ → ℝ) (t : ℝ) := (1 - t) * Real.exp (-J h t)
def density (h : ℝ → ℝ) (t : ℝ) := Real.exp (h t - J h t)
def excess (h h₀ : ℝ → ℝ) (t : ℝ) := (J h t - h t) - (J h₀ t - h₀ t)

structure Regular (h : ℝ → ℝ) : Prop where
  cont : ContinuousOn h (Icc (0 : ℝ) 1)
  int : IntervalIntegrable (kernel h) volume 0 1

variable {h h₀ : ℝ → ℝ}

lemma Regular.Jcont (a : Regular h) : ContinuousOn (J h) (Icc (0 : ℝ) 1) := by
  have h' := intervalIntegral.continuousOn_primitive_interval' a.int (left_mem_uIcc (a := 0) (b := 1))
  rw [uIcc_of_le zero_le_one] at h'
  exact h'

lemma Regular.Jderiv (a : Regular h) {t : ℝ} (ht : t ∈ Ioo (0 : ℝ) 1) :
    HasDerivAt (J h) (kernel h t) t := by
  have hint := a.int.def'
  rw [uIoc_of_le zero_le_one] at hint
  apply intervalIntegral.integral_hasDerivAt_right
  · apply a.int.mono_set
    rw [uIcc_of_le ht.1.le, uIcc_of_le zero_le_one]
    exact Icc_subset_Icc_right ht.2.le
  · exact ⟨Ioc 0 1, Ioc_mem_nhds ht.1 ht.2, hint.1⟩
  · have ha := a.cont.continuousAt (Icc_mem_nhds ht.1 ht.2)
    exact (ha.rexp.sub continuousAt_const).div
      (continuousAt_const.sub continuousAt_id) (sub_ne_zero.mpr ht.2.ne')

lemma Regular.densityCont (a : Regular h) : ContinuousOn (density h) (Icc (0 : ℝ) 1) :=
  (a.cont.sub a.Jcont).rexp

lemma Regular.survivalCont (a : Regular h) : ContinuousOn (survival h) (Icc (0 : ℝ) 1) :=
  (continuousOn_const.sub continuousOn_id).mul a.Jcont.neg.rexp

lemma Regular.survivalDeriv (a : Regular h) {t : ℝ} (ht : t ∈ Ioo (0 : ℝ) 1) :
    HasDerivAt (survival h) (-density h t) t := by
  have hn : 1 - t ≠ 0 := sub_ne_zero.mpr ht.2.ne'
  convert (((hasDerivAt_id' t).const_sub 1).mul (a.Jderiv ht).neg.exp) using 1
  · rfl
  simp only [Pi.neg_apply]
  unfold density kernel
  rw [sub_eq_add_neg (h t), Real.exp_add]
  field_simp
  ring

@[simp] lemma J_zero (h : ℝ → ℝ) : J h 0 = 0 := by simp [J]

/-- obligation: LEM-31-NORMALIZE
Total mass on the closed interval follows from the singular baseline at t = 1. -/
theorem normalized (a : Regular h) : (∫ t in (0 : ℝ)..1, density h t) = 1 := by
  have he := intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le
    (f' := fun t => -density h t) zero_le_one a.survivalCont
    (fun _ ht => a.survivalDeriv ht) (a.densityCont.neg.intervalIntegrable_of_Icc zero_le_one)
  rw [intervalIntegral.integral_neg] at he
  simpa [survival] using he

/-- obligation: LEM-31-RATIO
The probability identity used by population_bernstein, conditionally on z. -/
theorem ratio_normalized (a : Regular h) (h₀ : ℝ → ℝ) :
    (∫ t in (0 : ℝ)..1, Real.exp (-excess h h₀ t) * density h₀ t) = 1 := by
  have he (t : ℝ) : Real.exp (-excess h h₀ t) * density h₀ t = density h t := by
    unfold excess density
    rw [← Real.exp_add]
    congr 1
    ring
  simp_rw [he]
  exact normalized a

/-- obligation: LEM-31-IDENTITY
Product rule for -S₀ (J - J₀). Its boundary values vanish at 0 and 1. -/
theorem risk_identity (a : Regular h) (b : Regular h₀) :
    (∫ t in (0 : ℝ)..1, excess h h₀ t * density h₀ t) =
      ∫ t in (0 : ℝ)..1, gap (h t - h₀ t) * density h₀ t := by
  let G := fun t => -survival h₀ t * (J h t - J h₀ t)
  let L := fun t => excess h h₀ t * density h₀ t
  let R := fun t => gap (h t - h₀ t) * density h₀ t
  have hG : ContinuousOn G (Icc (0 : ℝ) 1) :=
    b.survivalCont.neg.mul (a.Jcont.sub b.Jcont)
  have hL : ContinuousOn L (Icc (0 : ℝ) 1) :=
    ((a.Jcont.sub a.cont).sub (b.Jcont.sub b.cont)).mul b.densityCont
  have hd := a.cont.sub b.cont
  have hR : ContinuousOn R (Icc (0 : ℝ) 1) :=
    ((hd.rexp.sub continuousOn_const).sub hd).mul b.densityCont
  have hD (t : ℝ) (ht : t ∈ Ioo (0 : ℝ) 1) : HasDerivAt G (L t - R t) t := by
    have hn : 1 - t ≠ 0 := sub_ne_zero.mpr ht.2.ne'
    convert ((b.survivalDeriv ht).neg.mul ((a.Jderiv ht).sub (b.Jderiv ht))) using 1
    simp only [Pi.neg_apply, Pi.sub_apply]
    unfold L R gap excess density survival kernel
    rw [sub_eq_add_neg (h₀ t) (J h₀ t), Real.exp_add, Real.exp_sub (h t) (h₀ t)]
    field_simp
    ring
  have iL : IntervalIntegrable L volume 0 1 := hL.intervalIntegrable_of_Icc zero_le_one
  have iR : IntervalIntegrable R volume 0 1 := hR.intervalIntegrable_of_Icc zero_le_one
  have he := intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le
    (f' := fun t => L t - R t) zero_le_one hG hD (iL.sub iR)
  rw [intervalIntegral.integral_sub iL iR] at he
  apply sub_eq_zero.mp
  simpa [G, survival] using he

end Endpoint

namespace Endpoint

/-- The clipped envelope in the proposed revision, at a fixed covariate. -/
structure Envelope (h : ℝ → ℝ) (B α : ℝ) : Prop where
  cont : ContinuousOn h (Icc (0 : ℝ) 1)
  nonneg : 0 ≤ B
  pos : 0 < α
  bound : ∀ t ∈ Icc (0 : ℝ) 1, |h t| ≤ B * (1 - t) ^ α

variable {h h₀ : ℝ → ℝ} {B α t : ℝ}

lemma Envelope.uniform (a : Envelope h B α) (ht : t ∈ Icc (0 : ℝ) 1) : |h t| ≤ B :=
  (a.bound t ht).trans (mul_le_of_le_one_right a.nonneg
    (Real.rpow_le_one (sub_nonneg.mpr ht.2) (sub_le_self _ ht.1) a.pos.le))

def majorant (B α s : ℝ) : ℝ := Real.exp B * B * (1 - s) ^ (α - 1)

private lemma exp_lip {x : ℝ} (hx : |x| ≤ B) :
    |Real.exp x - 1| ≤ Real.exp B * |x| := by
  have h := mul_le_mul_of_nonneg_right (Real.add_one_le_exp (-x)) (Real.exp_pos x).le
  rw [← Real.exp_add, neg_add_cancel, Real.exp_zero] at h
  have he : 1 ≤ Real.exp B := Real.one_le_exp_iff.mpr ((abs_nonneg x).trans hx)
  rw [abs_le]
  constructor
  · linarith [Real.add_one_le_exp x, neg_abs_le x, le_mul_of_one_le_left (abs_nonneg x) he]
  · calc
      _ ≤ Real.exp x * x := by linarith
      _ ≤ Real.exp x * |x| :=
        mul_le_mul_of_nonneg_left (le_abs_self x) (Real.exp_pos _).le
      _ ≤ _ := mul_le_mul_of_nonneg_right (Real.exp_monotone ((le_abs_self x).trans hx))
        (abs_nonneg x)

lemma Envelope.kernel_le (a : Envelope h B α) (ht : t ∈ Icc (0 : ℝ) 1) :
    ‖kernel h t‖ ≤ majorant B α t := by
  have hn := sub_nonneg.mpr ht.2
  unfold kernel majorant
  rw [Real.norm_eq_abs, abs_div, abs_of_nonneg hn]
  by_cases hz : 1 - t = 0
  · rw [hz, div_zero]
    exact mul_nonneg (mul_nonneg (Real.exp_pos _).le a.nonneg) (Real.rpow_nonneg le_rfl _)
  · rw [Real.rpow_sub_one hz, ← mul_div_assoc, mul_assoc (Real.exp B)]
    exact div_le_div_of_nonneg_right ((exp_lip (a.uniform ht)).trans
      (mul_le_mul_of_nonneg_left (a.bound t ht) (Real.exp_pos _).le)) hn

private lemma majorant_int (B : ℝ) (ha : 0 < α) :
    IntervalIntegrable (majorant B α) volume 0 1 := by
  have he : IntervalIntegrable (fun s : ℝ => s ^ (α - 1)) volume 0 1 :=
    intervalIntegral.intervalIntegrable_rpow' (by linarith)
  have hh := (he.comp_sub_left 1).symm.const_mul (Real.exp B * B)
  rw [sub_self, sub_zero] at hh
  exact hh

/-- obligation: LEM-31-INTEGRABLE
Power decay with any strictly positive exponent makes the residual kernel integrable. -/
theorem Envelope.regular (a : Envelope h B α) : Regular h := by
  refine ⟨a.cont, ?_⟩
  apply (majorant_int B a.pos).mono_fun'
  · rw [uIoc_of_le zero_le_one, ← Measure.restrict_congr_set Ioo_ae_eq_Ioc]
    have hh := a.cont.mono (Ioo_subset_Icc_self (a := 0) (b := 1))
    have hk : ContinuousOn (kernel h) (Ioo (0 : ℝ) 1) :=
      (hh.rexp.sub continuousOn_const).div (continuousOn_const.sub continuousOn_id)
        (fun _ ht => sub_ne_zero.mpr ht.2.ne')
    exact hk.aestronglyMeasurable measurableSet_Ioo
  · rw [uIoc_of_le zero_le_one]
    exact ae_restrict_of_forall_mem measurableSet_Ioc fun _ ht =>
      a.kernel_le ⟨ht.1.le, ht.2⟩

/-- obligation: LEM-31-JBOUND
Uniform control of the integrated correction, including its terminal value. -/
theorem Envelope.J_bound (a : Envelope h B α) (ht : t ∈ Icc (0 : ℝ) 1) :
    |J h t| ≤ Real.exp B * B / α := by
  have hi := majorant_int B a.pos
  have hit : IntervalIntegrable (majorant B α) volume 0 t := by
    apply hi.mono_set
    rw [uIcc_of_le ht.1, uIcc_of_le zero_le_one]
    exact Icc_subset_Icc_right ht.2
  have hp : 0 ≤ᵐ[volume.restrict (Ioc (0 : ℝ) 1)] majorant B α :=
    ae_restrict_of_forall_mem measurableSet_Ioc fun _ hs =>
      (norm_nonneg _).trans (a.kernel_le ⟨hs.1.le, hs.2⟩)
  rw [← Real.norm_eq_abs]
  calc
    _ ≤ ∫ s in (0 : ℝ)..t, majorant B α s :=
      intervalIntegral.norm_integral_le_of_norm_le ht.1
        (ae_of_all volume fun _ hs => a.kernel_le ⟨hs.1.le, hs.2.trans ht.2⟩) hit
    _ ≤ ∫ s in (0 : ℝ)..1, majorant B α s :=
      intervalIntegral.integral_mono_interval le_rfl ht.1 ht.2 hp hi
    _ = _ := by
      unfold majorant
      rw [intervalIntegral.integral_const_mul,
        intervalIntegral.integral_comp_sub_left (fun s : ℝ => s ^ (α - 1)),
        integral_rpow (Or.inl (by linarith [a.pos]))]
      simp [Real.zero_rpow a.pos.ne', div_eq_mul_inv]

/-- obligation: LEM-31-ENVELOPE
Uniform bound on the full excess likelihood loss with the manuscript constant. -/
theorem excess_bound (a : Envelope h B α) (b : Envelope h₀ B α) (ht : t ∈ Icc (0 : ℝ) 1) :
    |excess h h₀ t| ≤ 2 * B * (1 + Real.exp B / α) := by
  have ha := abs_le.mp (a.J_bound ht)
  have hb := abs_le.mp (b.J_bound ht)
  have hc := abs_le.mp (a.uniform ht)
  have hd := abs_le.mp (b.uniform ht)
  unfold excess
  rw [abs_le]
  simp only [div_eq_mul_inv] at *
  constructor <;> linarith
end Endpoint

namespace Endpoint
variable {Z : Type*} [MeasurableSpace Z] {P : Measure (ℝ × Z)} {ν : Measure Z}
    {h h₀ : Z → ℝ → ℝ} {B α : ℝ}

/-- An integral formulation of the specified joint law of (T,Z).
The first condition states the support, the second fixes the conditional density. -/
structure JointLaw (P : Measure (ℝ × Z)) (ν : Measure Z) (h₀ : Z → ℝ → ℝ) : Prop where
  support : ∀ᵐ y ∂P, y.1 ∈ Icc (0 : ℝ) 1
  integrate : ∀ F : ℝ × Z → ℝ, Integrable F P →
    (∫ y, F y ∂P) = ∫ z, (∫ t in (0 : ℝ)..1, F (t,z) * density (h₀ z) t) ∂ν

def residual (h h₀ : Z → ℝ → ℝ) (y : ℝ × Z) := h y.2 y.1 - h₀ y.2 y.1
def lossDiff (h h₀ : Z → ℝ → ℝ) (y : ℝ × Z) := excess (h y.2) (h₀ y.2) y.1

/-- obligation: LEM-31-JOINT
Average the two conditional identities with respect to an arbitrary covariate law. -/
theorem joint_identities [IsProbabilityMeasure ν]
    (law : JointLaw P ν h₀)
    (a : ∀ z, Envelope (h z) B α) (b : ∀ z, Envelope (h₀ z) B α)
    (hi : Integrable (lossDiff h h₀) P)
    (hg : Integrable (fun y => gap (residual h h₀ y)) P)
    (he : Integrable (fun y => Real.exp (-lossDiff h h₀ y)) P) :
    ((∫ y, lossDiff h h₀ y ∂P) = ∫ y, gap (residual h h₀ y) ∂P) ∧
    ((∫ y, Real.exp (-lossDiff h h₀ y) ∂P) = 1) := by
  constructor
  · rw [law.integrate _ hi, law.integrate _ hg]
    simp only [lossDiff, residual]
    apply integral_congr_ae
    apply ae_of_all
    intro z
    exact risk_identity (a z).regular (b z).regular
  · rw [law.integrate _ he]
    calc
      _ = ∫ _ : Z, (1 : ℝ) ∂ν := by
        simp only [lossDiff]
        apply integral_congr_ae
        apply ae_of_all
        intro z
        exact ratio_normalized (a z).regular (h₀ z)
      _ = 1 := by simp
end Endpoint

end DCDL31

