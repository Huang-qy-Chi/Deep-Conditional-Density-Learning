module
public import DCDL31.Endpoint
public import DCDL31.Tail

@[expose] public section
set_option autoImplicit false
noncomputable section
open MeasureTheory Set DCDL31.Endpoint
namespace DCDL31.Paper

def pathWeight (α s : ℝ) := α/2 * (1-s)^(α/2-1)
def pathDist (α : ℝ) (h g : ℝ → ℝ) := ∫ s in (0:ℝ)..1, pathWeight α s * |h s - g s|
def D₀ (B α : ℝ) := 2 * Real.exp B * Real.sqrt (2*B) / α

variable {B α t u : ℝ} {h g : ℝ → ℝ}

lemma pathWeight_int (ha : 0 < α) : IntervalIntegrable (pathWeight α) volume 0 1 := by
  have h : IntervalIntegrable (fun s : ℝ => s ^ (α/2-1)) volume 0 1 :=
    intervalIntegral.intervalIntegrable_rpow' (by linarith)
  have hh := (h.comp_sub_left 1).symm.const_mul (α/2)
  rw [sub_self,sub_zero] at hh
  exact hh

lemma pathWeight_one (ha : 0 < α) : (∫ s in (0:ℝ)..1, pathWeight α s) = 1 := by
  unfold pathWeight
  rw [intervalIntegral.integral_const_mul,
    intervalIntegral.integral_comp_sub_left (fun s : ℝ => s^(α/2-1)),
    integral_rpow (Or.inl (by linarith))]
  simp [Real.zero_rpow (show α/2 ≠ 0 by positivity)]
  field_simp

lemma pathWeight_pos (ha : 0 < α) {s : ℝ} (hs : s ≤ 1) : 0 ≤ pathWeight α s :=
  mul_nonneg (by positivity) (Real.rpow_nonneg (sub_nonneg.mpr hs) _)

lemma pathDist_nonneg (ha : 0 < α) (h g : ℝ → ℝ) : 0 ≤ pathDist α h g :=
  intervalIntegral.integral_nonneg zero_le_one fun _ hs =>
    mul_nonneg (pathWeight_pos ha hs.2) (abs_nonneg _)

private lemma exp_sub_le {x y : ℝ} (hx : |x| ≤ B) :
    Real.exp x - Real.exp y ≤ Real.exp B * |x-y| := by
  have h := mul_le_mul_of_nonneg_right (Real.add_one_le_exp (y-x)) (Real.exp_pos x).le
  rw [← Real.exp_add, sub_add_cancel] at h
  have hp := mul_le_mul_of_nonneg_right
    (Real.exp_monotone ((le_abs_self x).trans hx)) (abs_nonneg (x-y))
  linarith [mul_le_mul_of_nonneg_right (le_abs_self (x-y)) (Real.exp_pos x).le]

lemma kernel_comparison (a : Envelope h B α) (b : Envelope g B α)
    (hu : 0 < u) {s : ℝ} (hs : s ∈ Icc (0:ℝ) 1) :
    ‖kernel h s - kernel g s‖ ≤
      D₀ B α * ((pathWeight α s * |h s - g s|) / (2*u) + pathWeight α s * (u/2)) := by
  have hB := a.nonneg
  have ha := a.pos
  have hw := pathWeight_pos ha hs.2
  have hw' : 0 ≤ 1-s := sub_nonneg.mpr hs.2
  have he : |Real.exp (h s) - Real.exp (g s)| ≤ Real.exp B * |h s-g s| := by
    apply abs_le.mpr
    have he' := exp_sub_le (y := h s) (b.uniform hs)
    rw [abs_sub_comm (g s)] at he'
    exact ⟨by linarith,exp_sub_le (a.uniform hs)⟩
  let d := |h s-g s|
  have hd : 0 ≤ d := abs_nonneg _
  have hbound : d ≤ 2*B*(1-s)^α := (abs_sub _ _).trans
    ((add_le_add (a.bound s hs) (b.bound s hs)).trans_eq (by ring))
  have hy : d ≤ Real.sqrt (2*B)*(1-s)^(α/2) * (d/(2*u)+u/2) := by
    have hr := Real.sqrt_le_sqrt hbound
    rw [Real.sqrt_mul (by positivity), Real.sqrt_eq_rpow ((1-s)^α), ← Real.rpow_mul hw', show α*(1/2) = α/2 by ring] at hr
    have hy' : Real.sqrt d ≤ d/(2*u)+u/2 := by
      field_simp
      nlinarith [sq_nonneg (Real.sqrt d - u),Real.sq_sqrt hd]
    exact (Real.mul_self_sqrt hd).symm.le.trans
      (mul_le_mul hr hy' (Real.sqrt_nonneg _) ((Real.sqrt_nonneg _).trans hr))
  unfold kernel
  rw [Real.norm_eq_abs, ← sub_div, sub_sub_sub_cancel_right, abs_div, abs_of_nonneg hw']
  by_cases hz : 1-s = 0
  · rw [hz, div_zero]; unfold D₀; positivity
  refine (div_le_div_of_nonneg_right (he.trans
    (mul_le_mul_of_nonneg_left hy (Real.exp_pos _).le)) hw').trans_eq ?_
  unfold D₀ pathWeight d
  rw [Real.rpow_sub_one hz]
  field_simp

/-- The path estimate uses a linear majorant of sqrt at u². This keeps
the same radius and D₀ as the Jensen estimate on S18. -/
lemma path_J (a : Envelope h B α) (b : Envelope g B α)
    (ht : t ∈ Icc (0:ℝ) 1) (hu : 0 < u) :
    |J h t - J g t| ≤ D₀ B α * (pathDist α h g/(2*u) + u/2) := by
  let W := pathWeight α
  let G := fun s => W s * |h s - g s|
  let L := fun s => D₀ B α * (G s / (2*u) + W s * (u/2))
  have hw := pathWeight_int a.pos
  have hg : IntervalIntegrable G volume 0 1 :=
    hw.mul_continuousOn (by rw [uIcc_of_le zero_le_one]; exact (a.cont.sub b.cont).abs)
  have hl : IntervalIntegrable L volume 0 1 :=
    ((hg.div_const (2*u)).add (hw.mul_const (u/2))).const_mul _
  have hm : uIcc (0:ℝ) t ⊆ uIcc (0:ℝ) 1 := by
    rw [uIcc_of_le ht.1, uIcc_of_le zero_le_one]; exact Icc_subset_Icc_right ht.2
  have hp : 0 ≤ᵐ[volume.restrict (Ioc (0:ℝ) 1)] L :=
    ae_restrict_of_forall_mem measurableSet_Ioc fun s hs =>
      (norm_nonneg _).trans (kernel_comparison a b hu ⟨hs.1.le,hs.2⟩)
  unfold J
  rw [← intervalIntegral.integral_sub (a.regular.int.mono_set hm) (b.regular.int.mono_set hm),
    ← Real.norm_eq_abs]
  calc
    _ ≤ ∫ s in (0:ℝ)..t, L s :=
      intervalIntegral.norm_integral_le_of_norm_le ht.1
        (ae_of_all volume fun _ hs => kernel_comparison a b hu ⟨hs.1.le,hs.2.trans ht.2⟩)
        (hl.mono_set hm)
    _ ≤ ∫ s in (0:ℝ)..1, L s := intervalIntegral.integral_mono_interval le_rfl ht.1 ht.2 hp hl
    _ = _ := by
      unfold L W
      rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_add
        (hg.div_const (2*u)) (hw.mul_const (u/2)), intervalIntegral.integral_div,
        intervalIntegral.integral_mul_const, pathWeight_one a.pos,one_mul]
      rfl

end DCDL31.Paper

