# Evidence for the transport study

The citation keys match [references.bib](references.bib). These sources motivate a testable closure and a validation protocol. They provide no performance estimates for GraPHIC.

## Physics and validation

- [Lafleur et al. I](https://doi.org/10.1063/1.4948495) (`Lafleur2016PIC`) links correlated azimuthal electric-field and density fluctuations to enhanced cross-field mobility in a one-dimensional PIC study. [Part II](https://doi.org/10.1063/1.4948496) (`Lafleur2016`) develops a kinetic model of scattering and saturation. The GraPHIC Mach dependence, cusp suppression, numerical floors, multiplier bounds and smoothing are modeling choices. Their applicability to cusp geometries requires separate evidence.
- [Jorns](https://doi.org/10.1088/1361-6595/aae472) (`Jorns2018`) used symbolic regression of inferred collision frequencies from three Hall thrusters and tested on a fourth. Reserve whole operating points and geometries for evaluation. Neighbouring samples from one discharge share information.
- [Charoy et al.](https://doi.org/10.1088/1361-6595/ab46c5) (`Charoy2019`) compared seven PIC codes on an axial–azimuthal benchmark. Use its profiles and convergence checks for code verification. [Reza et al.](https://doi.org/10.1007/s44205-022-00019-6) (`Reza2022`) examined plasma coupling across different coordinate planes. Document which dimensions the reference calculation resolves and which it omits.
- [Marks and Jorns](https://doi.org/10.1088/1361-6595/accd18) (`MarksJorns2023`) found that closures fitting empirically inferred rates could depart from them in a coupled fluid simulation. Inference can be nonunique, and time averaging changes nonlinear relationships. Report both held-out rate errors and coupled discharge comparisons against the baseline under matched conditions.

## Scope of formal verification

[Lean 4](https://doi.org/10.1007/978-3-030-79876-5_37) (`Lean4`) checks statements against explicit definitions and hypotheses. A proof about exact rational arithmetic leaves floating-point rounding and compiled kernel correspondence as separate obligations.

[Mocz’s Noether example](https://github.com/pmocz/noether/blob/1933e485f5057260a14141e112b48dca61e7ebfa/examples/multiphysics/NEURAL_FLD.md) (`MoczNoether2026`) certifies properties of a trained radiation flux limiter. The [Lean source](https://github.com/pmocz/noether/blob/1933e485f5057260a14141e112b48dca61e7ebfa/lean/Noether/Library/NeuralLimiterShape.lean) proves monotonicity and also shows a lower bound fails at zero gradient. Its [arithmetic assumptions](https://github.com/pmocz/noether/blob/1933e485f5057260a14141e112b48dca61e7ebfa/README.md#what-a-checkmark-means-and-what-it-does-not) distinguish real arithmetic from explicitly rounded operations. This software example is methodological precedent. Its radiation bounds and accuracy figures do not transfer to electron transport.
