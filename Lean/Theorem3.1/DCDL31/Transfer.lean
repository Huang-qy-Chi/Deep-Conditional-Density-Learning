module
public import DCDL31.Path

@[expose] public section
set_option autoImplicit false
noncomputable section
open MeasureTheory Set DCDL31.Endpoint
namespace DCDL31.Paper

variable {Z ι : Type*} {n m : ℕ} {B α η : ℝ} {h : ι → Z → ℝ → ℝ} {h₀ : Z → ℝ → ℝ}

def time (t : ℝ) := max 0 (min 1 t)
lemma time_mem (t : ℝ) : time t ∈ Icc (0:ℝ) 1 :=
  ⟨le_max_left _ _, max_le zero_le_one (min_le_left _ _)⟩

/-- Off the support, extend the loss by clamping the time coordinate. -/
def loss (h h₀ : Z → ℝ → ℝ) (y : ℝ × Z) := excess (h y.2) (h₀ y.2) (time y.1)

def pointDist (h g : Z → ℝ → ℝ) (y : ℝ × Z) := |h y.2 (time y.1) - g y.2 (time y.1)|
def vertical (α : ℝ) (h g : Z → ℝ → ℝ) (y : ℝ × Z) := pathDist α (h y.2) (g y.2)

/-- Empirical L¹ distance under Q̄ = (Q + Q*)/2, expanded as integrals. -/
def mixed (α : ℝ) (h g : Z → ℝ → ℝ) (x : Sample (ℝ × Z) n) :=
  (avg (pointDist h g) x + avg (vertical α h g) x)/2

def radius (B α η : ℝ) := η^2 / (8 * (1+D₀ B α)^2)

def MixedCover (h : ι → Z → ℝ → ℝ) (α : ℝ) (x : Sample (ℝ × Z) n) (r : ℝ) (m : ℕ) :=
  ∃ a : Fin m → ι, ∀ i, ∃ j, mixed α (h i) (h (a j)) x ≤ r

lemma avg_loss {a b : Z → ℝ → ℝ} (ha : ∀ z, Envelope (a z) B α)
    (hb : ∀ z, Envelope (b z) B α) (hn : 0 < n) {u : ℝ}
    (hu : 0 < u) (x : Sample (ℝ × Z) n) :
    avg (fun y => |loss a h₀ y - loss b h₀ y|) x ≤
      avg (pointDist a b) x + D₀ B α * (avg (vertical α a b) x / (2*u) + u/2) := by
  have hp (y : ℝ × Z) :
      |loss a h₀ y - loss b h₀ y| ≤ pointDist a b y +
      D₀ B α * (vertical α a b y / (2*u) + u/2) := by
    unfold loss excess pointDist vertical
    rw [sub_sub_sub_cancel_right, sub_sub_sub_comm]
    exact (abs_sub _ _).trans ((add_le_add
      (path_J (ha y.2) (hb y.2) (time_mem y.1) hu) le_rfl).trans_eq (add_comm _ _))
  have hn' : (0:ℝ) < n := by exact_mod_cast hn
  unfold avg
  refine (mul_le_mul_of_nonneg_left (Finset.sum_le_sum (s := Finset.univ)
    (fun j _ => hp (x j))) (by positivity : 0 ≤ (n:ℝ)⁻¹)).trans_eq ?_
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_add_distrib,
    ← Finset.sum_div, Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul]
  field_simp

lemma D₀_nonneg (_hB : 0 ≤ B) (ha : 0 < α) : 0 ≤ D₀ B α := by unfold D₀; positivity

/-- obligation: LEM-31-PATH-COVER
S18, same radius as the paper. No regularity of the covariate measure is used. -/
theorem transfer (hn : 0 < n) (he : 0 < η) (he' : η ≤ 1)
    (henv : ∀ i z, Envelope (h i z) B α) {x : Sample (ℝ × Z) n}
    (hc : MixedCover h α x (radius B α η) m) :
    Cover (fun i => loss (h i) h₀) x η m := by
  obtain ⟨a,ha⟩ := hc
  refine ⟨a, fun i => ?_⟩
  obtain ⟨j,hj⟩ := ha i
  refine ⟨j, ?_⟩
  have env := henv i (x ⟨0,hn⟩).2
  let D := D₀ B α
  let u := η/(2*(1+D))
  have hD : 0 ≤ D := D₀_nonneg env.nonneg env.pos
  have hu : 0 < u := by unfold u; positivity
  have hu' : u ≤ 1 := by unfold u; rw [div_le_iff₀ (by positivity)]; linarith
  have hv : 0 ≤ avg (vertical α (h i) (h (a j))) x :=
    mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => pathDist_nonneg env.pos _ _)
  have hp : 0 ≤ avg (pointDist (h i) (h (a j))) x :=
    mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => abs_nonneg _)
  have heq : radius B α η = u^2/2 := by
    have hs : 0 < 1 + D₀ B α := by change 0 < 1 + D; positivity
    unfold radius u D; field_simp; norm_num
  unfold mixed at hj
  rw [heq] at hj
  refine (avg_loss (henv i) (henv (a j)) hn hu x).trans ?_
  have hq : avg (vertical α (h i) (h (a j))) x / (2*u) + u/2 ≤ u := by
    rw [← le_sub_iff_add_le, div_le_iff₀ (by positivity)]; linarith
  have hη : η = 2*(1+D)*u := by unfold u; field_simp
  have hm := mul_le_mul_of_nonneg_left hq hD
  unfold D at hm hη hD
  linarith only [hj,hv,hm,hη,mul_le_mul_of_nonneg_left hu' hu.le, he, mul_nonneg hD hu.le]

end DCDL31.Paper

