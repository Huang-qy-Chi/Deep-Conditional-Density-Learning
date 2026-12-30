module
public import DCDL31.Relative

@[expose] public section
set_option autoImplicit false
noncomputable section
open MeasureTheory Set ProbabilityTheory
namespace DCDL31.Paper

variable {Y ι : Type*}
    {n : ℕ} {K t : ℝ} {f : ι → Y → ℝ}

def score (K : ℝ) (v s : Bool) (a : ℝ) : ℝ :=
  (if s = v then a else -a) - a^2/(48*K)

lemma score_lip {a b : ℝ} (hK : 0 < K) (ha : |a| ≤ K) (hb : |b| ≤ K) (v s : Bool) :
    score K v s a ≤ score K v s b + 25/24*|a-b| := by
  have h : (b^2-a^2)/(48*K) ≤ |a-b|/24 := by
    rw [div_le_iff₀ (by positivity : 0 < 48*K)]
    have hh := (abs_le.mp (sq_diff ha hb)).1
    linarith
  rw [sub_div] at h
  unfold score
  split <;> linarith [le_abs_self (a-b), neg_le_abs (a-b)]

lemma score_mgf (hK : 0 < K) (v : Bool) (a : ℝ) :
    (∑ s : Bool, Real.exp ((24*K)⁻¹ * score K v s a)) ≤ 2 := by
  let b := (24*K)⁻¹ * a
  have aux : Real.exp (b - b^2/2) + Real.exp (-b - b^2/2) ≤ 2 := by
    have hh := mul_le_mul_of_nonneg_right (Real.cosh_le_exp_half_sq b)
      (Real.exp_pos (-(b^2/2))).le
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero, Real.cosh_eq] at hh
    rw [sub_eq_add_neg, sub_eq_add_neg, Real.exp_add, Real.exp_add (-b)]
    linarith
  have e : (24*K)⁻¹*(a^2/(48*K)) = b^2/2 := by unfold b; field_simp; ring
  rw [Fintype.sum_bool]
  cases v <;> simp only [score, Bool.false_eq_true, Bool.true_eq_false, ↓reduceIte,
    mul_sub, mul_neg, e] <;> unfold b at aux <;> linarith

abbrev Signs (n : ℕ) := Fin n → Bool
def total (K : ℝ) (v : Bool) (σ : Signs n) (g : Y → ℝ) (x : Sample Y n) :=
  ∑ j, score K v (σ j) (g (x j))

lemma total_mgf (hK : 0 < K) (v : Bool) (g : Y → ℝ) (x : Sample Y n) :
    (∑ σ : Signs n, Real.exp ((24*K)⁻¹ * total K v σ g x)) ≤ 2^n := by
  let F := fun (j : Fin n) s => Real.exp ((24*K)⁻¹ * score K v s (g (x j)))
  calc
    _ = ∑ σ : Signs n, ∏ j, F j (σ j) := by simp only [total, Finset.mul_sum, Real.exp_sum, F]
    _ = ∏ j, ∑ s, F j s := (Fintype.prod_sum F).symm
    _ ≤ ∏ _j : Fin n, (2:ℝ) := Finset.prod_le_prod₀
      (fun _ _ => Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)
      (fun _ _ => score_mgf hK v _)
    _ = _ := by simp

def weight {m : ℕ} (f : ι → Y → ℝ) (a : Fin m → ι) (K t : ℝ) (v : Bool)
    (x : Sample Y n) (σ : Signs n) : ℝ :=
  ∑ j, Real.exp ((24*K)⁻¹ * total K v σ (f (a j)) x) * Real.exp (-(n*t)/(384*K))

lemma weight_sum {m : ℕ} (a : Fin m → ι) (hK : 0 < K) (v : Bool) (x : Sample Y n) :
    (∑ σ, weight f a K t v x σ) ≤ 2^n * m * Real.exp (-(n*t)/(384*K)) := by
  unfold weight
  rw [Finset.sum_comm]
  refine (Finset.sum_le_sum (g := fun _ => 2^n * Real.exp (-(n*t)/(384*K))) ?_).trans ?_
  · intro j _
    rw [← Finset.sum_mul]
    exact mul_le_mul_of_nonneg_right (total_mgf hK v _ _) (Real.exp_pos _).le
  · simp; linarith

lemma weight_one {m : ℕ} (hn : 0 < n) (hK : 0 < K) (ht : 0 < t)
    (henv : ∀ i y, |f i y| ≤ K) {a : Fin m → ι} {x : Sample Y n}
    (ha : ∀ i, ∃ j, avg (fun y => |f i y - f (a j) y|) x ≤ t/26)
    {v : Bool} {σ : Signs n} {i : ι}
    (hi : n*(5*t/48) < total K v σ (f i) x) :
    1 ≤ weight f a K t v x σ := by
  have hn' : (0:ℝ) < n := by exact_mod_cast hn
  obtain ⟨j,hj⟩ := ha i
  unfold avg at hj
  rw [inv_mul_le_iff₀ hn'] at hj
  have hs : total K v σ (f i) x ≤ total K v σ (f (a j)) x +
      25/24 * ∑ l, |f i (x l) - f (a j) (x l)| := by
    unfold total
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_le_sum fun l _ => score_lip hK (henv _ _) (henv _ _) v (σ l)
  have hc : n*(5*t/78) ≤ total K v σ (f (a j)) x := by linarith
  unfold weight
  refine le_trans ?_ (Finset.single_le_sum
    (f := fun j => Real.exp ((24*K)⁻¹ * total K v σ (f (a j)) x) *
      Real.exp (-(n*t)/(384*K))) (fun _ _ => by positivity) (Finset.mem_univ j))
  rw [← Real.exp_add, Real.one_le_exp_iff]
  field_simp
  linarith only [hc, mul_pos hn' ht]

def swapBy (σ : Signs n) (z : Sample Y n × Sample Y n) : Sample Y n × Sample Y n :=
  (fun j => if σ j then z.2 j else z.1 j, fun j => if σ j then z.1 j else z.2 j)

lemma swap_law [MeasurableSpace Y] (P : Measure Y) [IsProbabilityMeasure P] (σ : Signs n) :
    MeasurePreserving (swapBy σ) ((iid P n).prod (iid P n)) ((iid P n).prod (iid P n)) := by
  have h := measurePreserving_arrowProdEquivProdArrow Y Y (Fin n) (fun _ => P) (fun _ => P)
  let τ := fun j (p : Y × Y) => if σ j then p.swap else p
  have hp (j) : MeasurePreserving (τ j) (P.prod P) (P.prod P) := by
    unfold τ
    cases σ j
    · exact MeasurePreserving.id _
    · exact Measure.measurePreserving_swap
  have H := h.comp ((measurePreserving_pi _ _ hp).comp h.symm)
  convert H using 1
  funext z
  apply Prod.ext
  · funext j
    change (if σ j then z.2 j else z.1 j) = (τ j (z.1 j, z.2 j)).1
    unfold τ; split <;> rfl
  · funext j
    change (if σ j then z.1 j else z.2 j) = (τ j (z.1 j, z.2 j)).2
    unfold τ; split <;> rfl

end DCDL31.Paper

