module
public import DCDL31.Transfer

@[expose] public section
set_option autoImplicit false
noncomputable section
open MeasureTheory Set DCDL31.Endpoint
namespace DCDL31.Paper

variable {Z ι : Type*} {n m : ℕ} {B α V : ℝ} {h : ι → Z → ℝ → ℝ} {h₀ : Z → ℝ → ℝ}

def logCover (B V r : ℝ) :=
  Real.log 3 + V * Real.log ((8 * Real.exp 1 * B / r) * Real.log (12 * Real.exp 1 * B / r))

/-- External entropy theorem, Györfi et al. (2002), Thm 9.4 in the
internal-cover version on S20. The class here is the regular part, not
the loss. The measure is the mixture in 'mixed'. -/
def Gyorfi94 (h : ι → Z → ℝ → ℝ) (B α V : ℝ) (n : ℕ) :=
  ∀ r : ℝ, 0 < r → r/2 < (2*B)/4 → ∀ x : Sample (ℝ × Z) n,
    ∃ m : ℕ, 0 < m ∧ MixedCover h α x r m ∧ Real.log m ≤ logCover B V r

def scale (B α : ℝ) := 96 * Real.exp 1 * B * (1 + D₀ B α)^2
def entropyConst (B α : ℝ) :=
  1 + Real.log 14 + Real.log 3 + 2 * Real.log (scale B α) + 4

lemma scale_gt (hB : 1 ≤ B) (ha : 0 < α) : 1 < scale B α := by
  have hd := D₀_nonneg (by linarith : 0 ≤ B) ha
  have he := Real.add_one_le_exp (1:ℝ)
  unfold scale
  have h1 : 1 ≤ (1+D₀ B α)^2 := by nlinarith
  have h2 : 1 < 96*Real.exp 1*B := by
    nlinarith [mul_le_mul_of_nonneg_left hB (Real.exp_pos 1).le]
  exact h2.trans_le (le_mul_of_one_le_right (by linarith) h1)

lemma entropyConst_pos (hB : 1 ≤ B) (ha : 0 < α) : 0 < entropyConst B α := by
  unfold entropyConst
  linarith [Real.log_pos (scale_gt hB ha), Real.log_pos (show (1:ℝ)<14 by norm_num),
    Real.log_pos (show (1:ℝ)<3 by norm_num)]

lemma log_order (hn : 0 < n) (hB : 1 ≤ B) (ha : 0 < α) (hV : 1 ≤ V) :
    1 + (Real.log 14 + logCover B V (radius B α (1/n))) ≤
      entropyConst B α * V * Real.log (Real.exp 1 * n) := by
  have hn1 : (1:ℝ) ≤ n := by exact_mod_cast hn
  have hn' : (0:ℝ) < n := by positivity
  have hd := D₀_nonneg (by linarith : 0 ≤ B) ha
  have hB' : 0 < B := by linarith
  let r := radius B α (1/n)
  have hr : 0 < r := by unfold r radius; positivity
  let x := 12 * Real.exp 1 * B / r
  have hx : x = scale B α * n^2 := by unfold x scale r radius; field_simp; ring
  have hx1 : 1 < x := by
    rw [hx]
    exact (scale_gt hB ha).trans_le (le_mul_of_one_le_right
      (by linarith [scale_gt hB ha]) (by nlinarith))
  have hl : Real.log (8 * Real.exp 1 * B / r * Real.log x) ≤
      2 * Real.log (scale B α) + 4 * Real.log n := by
    have hlog := Real.log_pos hx1
    have h8 : 8 * Real.exp 1 * B / r ≤ x := by
      unfold x; apply div_le_div_of_nonneg_right _ hr.le
      linarith [mul_pos (Real.exp_pos 1) hB']
    have hl' := Real.log_le_log (by positivity : 0 < 8 * Real.exp 1 * B / r * Real.log x)
      (mul_le_mul h8 (by linarith [Real.log_le_sub_one_of_pos (show 0 < x by linarith)] :
        Real.log x ≤ x) hlog.le (by linarith))
    refine hl'.trans_eq ?_
    rw [← sq, Real.log_pow, hx, Real.log_mul (by linarith [scale_gt hB ha]) (by positivity),
      Real.log_pow]
    push_cast; ring
  have hp := mul_le_mul_of_nonneg_left hl (show 0 ≤ V by linarith)
  have hl₁ := Real.log_nonneg hn1
  have hl₂ := Real.log_pos (scale_gt hB ha)
  have h₀ : 0 ≤ 1+Real.log 14+Real.log 3 := by
    linarith [Real.log_pos (show (1:ℝ)<14 by norm_num),Real.log_pos (show (1:ℝ)<3 by norm_num)]
  rw [Real.log_mul (Real.exp_pos _).ne' hn'.ne',Real.log_exp]
  unfold entropyConst logCover
  unfold x r at hp
  have hv : 0 ≤ V := by linarith
  linarith only [hp, mul_le_mul_of_nonneg_left hV h₀,
    mul_nonneg (mul_nonneg h₀ hv) hl₁,
    mul_nonneg (mul_nonneg hl₂.le hv) hl₁, hv]

lemma MixedCover.enlarge {r : ℝ} {x : Sample (ℝ × Z) n} {k : ℕ}
    (hc : MixedCover h α x r k) (hk : 0 < k) (hkm : k ≤ m) :
    MixedCover h α x r m := by
  obtain ⟨a,ha⟩ := hc
  let b : Fin m → ι := fun j => if hj : j.val < k then a ⟨j.val,hj⟩ else a ⟨0,hk⟩
  refine ⟨b, fun i => ?_⟩
  obtain ⟨j,hj⟩ := ha i
  refine ⟨Fin.castLE hkm j, ?_⟩
  simpa [b,j.isLt] using hj

/-- obligation: LEM-31-ENTROPY
Pass from the per-sample regular-component entropy theorem to a fixed
integer bound for all loss nets. -/
theorem loss_entropy (hn : 0 < n) (hB : 1 ≤ B) (ha : 0 < α) (hV : 1 ≤ V)
    (henv : ∀ i z, Envelope (h i z) B α) (gy : Gyorfi94 h B α V n)
    (z : Z) :
    ∃ m : ℕ, 0 < m ∧ (∀ x : Sample (ℝ × Z) n,
      Cover (fun i => loss (h i) h₀) x (1/n) m) ∧
      1 + Real.log (14*m) ≤ entropyConst B α * V * Real.log (Real.exp 1 * n) := by
  have hn1 : (1:ℝ) ≤ n := by exact_mod_cast hn
  have he : 0 < 1/(n:ℝ) := by positivity
  have he' : 1/(n:ℝ) ≤ 1 := one_div_le_one_div_of_le (by norm_num) hn1 |>.trans (by norm_num)
  have hd := D₀_nonneg (by linarith : 0 ≤ B) ha
  let r := radius B α (1/n)
  have hr : 0 < r := by unfold r radius; positivity
  have hr' : r/2 < (2*B)/4 := by
    have hr1 : r ≤ 1/8 := by
      unfold r radius
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      nlinarith [pow_le_pow_left₀ he.le he' 2]
    linarith
  let m := ⌊Real.exp (logCover B V r)⌋₊
  have hbound (k : ℕ) (hlog : Real.log k ≤ logCover B V r) : k ≤ m :=
    Nat.le_floor (Real.le_exp_of_log_le hlog)
  obtain ⟨k,hk,_,hl⟩ := gy r hr hr' (fun _ => (0,z))
  have hm := lt_of_lt_of_le hk (hbound k hl)
  refine ⟨m, hm, fun x => ?_, ?_⟩
  · obtain ⟨j,hj,hc,hj'⟩ := gy r hr hr' x
    exact transfer hn he he' henv (hc.enlarge hj (hbound j hj'))
  · have hlog : Real.log m ≤ logCover B V r :=
      (Real.log_le_iff_le_exp (by positivity)).mpr (Nat.floor_le (Real.exp_pos _).le)
    rw [Real.log_mul (by norm_num) (by positivity)]
    exact (add_le_add le_rfl (add_le_add le_rfl hlog)).trans (log_order hn hB ha hV)

end DCDL31.Paper

