module
public import DCDL31.A320

@[expose] public section
set_option autoImplicit false
noncomputable section
open MeasureTheory Set Filter DCDL31.Endpoint
open scoped Topology
namespace DCDL31.Paper

variable {Z ι : Type*} {n : ℕ} {B α V S D C : ℝ} {h raw : ι → Z → ℝ → ℝ}

/-- Upper bound on two plus the pseudodimension, expressed through
strict subgraphs. Repeated sample points cannot be shattered. -/
def PdimBound (h : ι → Z → ℝ → ℝ) (V : ℝ) : Prop :=
  ∀ (k : ℕ) (z : Fin k → Z) (s r : Fin k → ℝ), (∀ j, s j ∈ Icc (0:ℝ) 1) →
    (∀ b : Fin k → Prop, ∃ i, ∀ j, (r j < h i (z j) (s j) ↔ b j)) → k + (2:ℝ) ≤ V

/-- Projection in A2, restricted to the time support. -/
def Projects (raw h : ι → Z → ℝ → ℝ) (B α : ℝ) : Prop :=
  ∀ i z s, s ∈ Icc (0:ℝ) 1 →
    h i z s = max (-(B*(1-s)^α)) (min (B*(1-s)^α) (raw i z s))

/-- obligation: LEM-31-PDIM
Each shattered threshold lies in the nonconstant part of its clipping map.
Translation by B just shifts all thresholds. -/
theorem clip_pdim (hproj : Projects raw h B α) (hp : PdimBound raw V) (c : ℝ) :
    PdimBound (fun i z t => h i z t + c) V := by
  intro k z s r hs hsh
  obtain ⟨i₀,h₀⟩ := hsh (fun _ => False)
  obtain ⟨i₁,h₁⟩ := hsh (fun _ => True)
  apply hp k z s (fun j => r j - c) hs
  intro b
  obtain ⟨i,hi⟩ := hsh b
  refine ⟨i,fun j => ?_⟩
  have hlow : ¬ r j < h i₀ (z j) (s j) + c := fun h' => (h₀ j).mp h'
  have hupp : r j < h i₁ (z j) (s j) + c := (h₁ j).mpr trivial
  rw [hproj _ _ _ (hs j), ← sub_lt_iff_lt_add, lt_max_iff] at hlow hupp
  have hl := not_or.mp hlow |>.1
  have hu := (lt_min_iff.mp (hupp.resolve_left hl)).1
  dsimp only at hi
  rw [← hi j, hproj _ _ _ (hs j), ← sub_lt_iff_lt_add, lt_max_iff, lt_min_iff]
  simp [hl,hu]

/-- Györfi 9.4, stated for the shifted class in [0,2B].
The distance in the conclusion is translation invariant. -/
def Packing94 (h : ι → Z → ℝ → ℝ) (B α V : ℝ) (n : ℕ) : Prop :=
  (∀ i z t, t ∈ Icc (0:ℝ) 1 → h i z t + B ∈ Icc 0 (2*B)) →
  PdimBound (fun i z t => h i z t + B) V → Gyorfi94 h B α V n

variable [MeasurableSpace Z] {P : Measure (ℝ × Z)} [IsProbabilityMeasure P]
    {ν : Measure Z} [IsProbabilityMeasure ν] {h₀ : Z → ℝ → ℝ}
    {fit : Sample (ℝ × Z) n → Z → ℝ → ℝ}

/-- obligation: THM-31-NETWORK
Network-facing version of (A3.20) with explicit external theorem inputs.
S,D are the parameter count and depth supplied by the architecture. -/
theorem network_A320 [Countable ι]
    (hn : 0 < n) (hB : 1 ≤ B) (ha : 0 < α) (hV : 1 ≤ V)
    (law : JointLaw P ν h₀) (henv : ∀ i z, Envelope (h i z) B α)
    (htrue : ∀ z, Envelope (h₀ z) B α) (hm : ∀ i, Measurable (loss (h i) h₀))
    (hdense : ∀ x, ∃ a : ℕ → ι, ∀ z, ∀ s ∈ Icc (0:ℝ) 1,
      Tendsto (fun k => h (a k) z s) atTop (𝓝 (fit x z s)))
    (hint : Integrable (offset P h₀ fit) (iid P n))
    {base : ℝ × Z → ℝ} (hbase : Integrable base P)
    (hproj : Projects raw h B α)
    (gy11 : Gyorfi116 P ι n) (gy9 : Packing94 h B α V n)
    (hraw : PdimBound raw V) (hBartlett : V ≤ C*S*D*Real.log (2*S)) :
    (∫ x, rawDeviation P h₀ fit base x ∂iid P n) ≤
      (rateConst B α*C)*S*D*Real.log (2*S)*Real.log (Real.exp 1*n)/n := by
  have hb (i z t) (ht : t ∈ Icc (0:ℝ) 1) : h i z t + B ∈ Icc 0 (2*B) := by
    have hq := abs_le.mp ((henv i z).uniform ht)
    exact ⟨by linarith, by linarith⟩
  have h9 := gy9 hb (clip_pdim hproj hraw B)
  have hr := A320 hn hB ha hV law henv htrue hm hdense hint hbase gy11 h9 hBartlett
  exact hr.1.trans hr.2

end DCDL31.Paper

