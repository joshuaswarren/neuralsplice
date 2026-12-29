import NeuralSplice.Specs.Repair
import NeuralSplice.Proofs.Boundary.managed_serial

namespace NeuralSplice.Repair

open Boundary

theorem repair_serial {State : Type} (step : State → Nat → State) (init : State)
    (prior draft first fresh : List Nat) (anchor : Nat) (fit : draft.length ≤ 7)
    (room : matchLen draft first < first.length)
    (freshRoom : matchLen ((draft.drop (matchLen draft first + 1)).take 7) fresh < fresh.length) :
    Claims.repair_serial step init prior draft first fresh anchor fit room freshRoom := by
  unfold Claims.repair_serial
  dsimp only
  obtain ⟨bound, _, same⟩ := Boundary.first_miss draft first
  rw [Ring.managed_keeps prior anchor fit bound, same]
  exact Boundary.managed_serial step init (prior ++ anchor :: first.take (matchLen draft first))
    (draft.drop (matchLen draft first + 1)) fresh (getElem first (matchLen draft first) room)
    7 (by decide) freshRoom

end NeuralSplice.Repair
