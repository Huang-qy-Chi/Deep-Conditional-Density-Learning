module

public import DCDL31.Endpoint
public import DCDL31.Bounds
public import DCDL31.Network

@[expose] public section
set_option autoImplicit false
noncomputable section
open MeasureTheory Set Filter
open scoped Topology

namespace DCDL31
open Endpoint

variable {Z Ω W ι I J₀ : Type*} [MeasurableSpace Z] [MeasurableSpace Ω] [MeasurableSpace W]
    {P : Measure (ℝ × Z)} [IsProbabilityMeasure P]
    {ν : Measure Z} [IsProbabilityMeasure ν]
    {μ : Measure Ω}
    {ρ : Measure W} [IsProbabilityMeasure ρ]

/-- obligation: LEM-31-MODEL-BERNSTEIN
The actual endpoint model supplies the normalization and loss envelope. -/
theorem model_bernstein {h h₀ : Z → ℝ → ℝ} {B α : ℝ}
    (law : JointLaw P ν h₀)
    (a : ∀ z, Envelope (h z) B α) (b : ∀ z, Envelope (h₀ z) B α)
    (hi : Integrable (lossDiff h h₀) P)
    (h₂ : Integrable (fun y => lossDiff h h₀ y ^ 2) P)
    (hg : Integrable (fun y => gap (Endpoint.residual h h₀ y)) P)
    (he : Integrable (fun y => Real.exp (-lossDiff h h₀ y)) P) :
    (∫ y, lossDiff h h₀ y ^ 2 ∂P) ≤
      2 * (1 + 2 * B * (1 + Real.exp B / α)) * (∫ y, lossDiff h h₀ y ∂P) := by
  apply population_bernstein _ hi h₂ he (joint_identities law a b hi hg he).2
  exact law.support.mono fun y hy => excess_bound (a y.2) (b y.2) hy

variable [Nonempty ι] [Fintype I] [Nonempty I] [Finite J₀]
    {h : ι → Z → ℝ → ℝ} {h₀ : Z → ℝ → ℝ}

local notation "U" => (fun i => Endpoint.residual (h i) h₀)
local notation "G" => (fun i => lossDiff (h i) h₀)

/-- obligation: THM-31-REVISED
Conditional statistical reduction for the repaired theorem. P evaluates a fresh
observation, μ governs the training sample and ρ the auxiliary experiment. I indexes
a finite net, J₀ indexes open strips. The ghost-sample comparison, construction
of the loss net, its entropy, the net MGF, and pointwise approximants are inputs. -/
theorem revised31
    {B α A C V θ : ℝ} {n : ℕ} (hn : 0 < n) (hθ : 0 < θ)
    (law : JointLaw P ν h₀)
    (a : ∀ i z, Envelope (h i z) B α) (b : ∀ z, Envelope (h₀ z) B α)
    (hu : ∀ i, Integrable (fun y => U i y ^ 2) P)
    (hi : ∀ i, Integrable (G i) P)
    (hg : ∀ i, Integrable (fun y => gap (U i y)) P)
    (he : ∀ i, Integrable (fun y => Real.exp (-G i y)) P)
    {emp : Ω → ι → ℝ} {fit : Ω → ι} {err : Ω → ℝ}
    (hfit : Integrable (fun ω => mse P U (fit ω)) μ)
    (herr : Integrable err μ)
    (hem : ∀ i, Integrable (fun ω => emp ω i) μ)
    (hunbiased : ∀ i, (∫ ω, emp ω i ∂μ) = risk P G i)
    (herm : ∀ i, ∀ᵐ ω ∂μ, emp ω (fit ω) ≤ emp ω i + err ω)
    (hoff : Integrable (fun ω => risk P G (fit ω) - 2 * emp ω (fit ω)) μ)
    {Zmax : W → ℝ} {X : I → W → ℝ}
    (hz : Integrable Zmax ρ)
    (hghost : (∫ ω, risk P G (fit ω) - 2 * emp ω (fit ω) ∂μ) ≤ ∫ w, Zmax w ∂ρ)
    (hcover : ∀ᵐ w ∂ρ, ∃ j, Zmax w ≤ X j w + 8 / n)
    (hint : ∀ j, Integrable (fun w => Real.exp ((θ * n) * X j w)) ρ)
    (hmgf : ∀ j, (∫ w, Real.exp ((θ * n) * X j w) ∂ρ) ≤ 1)
    (hsize : Real.log (Fintype.card I) ≤ C * V * Real.log (Real.exp 1 * n))
    {δ : ℕ → ℝ} {q : J₀ → ℝ × Z → ℝ}
    (hδ : Tendsto δ atTop (𝓝 0))
    (happrox : ∀ k, ∃ i, ∀ y : ℝ × Z, y.1 ∈ Icc (0 : ℝ) 1 →
      (∀ j, ¬ (0 < q j y ∧ q j y < δ k)) → |U i y| ≤ A) :
    Real.exp (-(2 * B)) / 2 * (∫ ω, mse P U (fit ω) ∂μ) ≤
      8 / n + C * V * Real.log (Real.exp 1 * n) / (θ * n) +
        Real.exp (2 * B) * A ^ 2 + 2 * (∫ ω, err ω ∂μ) := by
  have hb (i : ι) (y : ℝ × Z) (hy : y.1 ∈ Icc (0 : ℝ) 1) : |U i y| ≤ 2 * B := by
    unfold Endpoint.residual
    exact (abs_sub _ _).trans (by
      rw [two_mul]
      exact add_le_add ((a i y.2).uniform hy) ((b y.2).uniform hy))
  have hsq (i : ι) (y : ℝ × Z) (hy : y.1 ∈ Icc (0 : ℝ) 1) : U i y ^ 2 ≤ (2 * B) ^ 2 := by
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (hb i y hy) 2
  have hA : (⨅ i, mse P U i) ≤ A ^ 2 :=
    strip_approximation (D := {y : ℝ × Z | y.1 ∈ Icc (0 : ℝ) 1})
      law.support hδ hu hsq happrox
  have ht : 0 < θ * (n : ℝ) := by positivity
  have hS := hghost.trans (finite_net_bound ht hz hcover hint hmgf)
  have hcmp := conditional_oracle (P := P) (μ := μ) (γ := G) (u := U)
    (fun i => law.support.mono (hb i)) hu hg
    (fun i => (joint_identities law (a i) b (hi i) (hg i) (he i)).1)
    hfit herr hem hunbiased herm hoff hS
  exact hcmp.trans (add_le_add (add_le_add
    (add_le_add le_rfl (div_le_div_of_nonneg_right hsize ht.le))
    (mul_le_mul_of_nonneg_left hA (Real.exp_pos _).le)) le_rfl)

end DCDL31

