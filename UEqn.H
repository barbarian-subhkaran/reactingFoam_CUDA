// Assemble and constrain the momentum equation on the host.
MRF.correctBoundaryVelocity(U);

tmp<fvVectorMatrix> tUEqn
(
    fvm::ddt(rho, U)
  + fvm::div(phi, U)
  + MRF.DDt(rho, U)
  + turbulence->divDevRhoReff(U)
 ==
    fvOptions(rho, U)
);

fvVectorMatrix& UEqn = tUEqn.ref();

UEqn.relax();
fvOptions.constrain(UEqn);

if (pimple.momentumPredictor())
{
    // Form the pressure-gradient contribution on the host.
    tmp<volVectorField> tGradP = fvc::grad(p);
    const volVectorField& gradP = tGradP();

    // TODO: Implement this adapter:
    // 1. Export the constrained fvVectorMatrix and RHS.
    // 2. Solve the resulting vector system on the GPU.
    // 3. Copy the updated U back into the OpenFOAM field.
    cudaMomentumSolver.solve(UEqn, gradP, U);

    fvOptions.correct(U);
    K = 0.5*magSqr(U);
}
