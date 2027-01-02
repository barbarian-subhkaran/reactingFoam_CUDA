const volScalarField& psi = thermo.psi();
const volScalarField& T   = thermo.T();

const label inertIndex =
    composition.species().find(inertSpecie);

const scalarField& psiInternal = psi.primitiveField();
const scalarField& tInternal   = T.primitiveField();

const std::size_t nCells = psiInternal.size();

scalar* dPsi = nullptr;
scalar* dT   = nullptr;

if (nCells != 0)
{
    cudaError_t err = cudaMalloc(
        reinterpret_cast<void**>(&dPsi),
        nCells * sizeof(scalar)
    );
    if (err != cudaSuccess)
    {
        FatalErrorInFunction
            << "cudaMalloc(dPsi) failed: " << cudaGetErrorString(err)
            << exit(FatalError);
    }

    err = cudaMalloc(
        reinterpret_cast<void**>(&dT),
        nCells * sizeof(scalar)
    );
    if (err != cudaSuccess)
    {
        cudaFree(dPsi);
        FatalErrorInFunction
            << "cudaMalloc(dT) failed: " << cudaGetErrorString(err)
            << exit(FatalError);
    }

    err = cudaMemcpy(
        dPsi, &psiInternal[0],
        nCells * sizeof(scalar),
        cudaMemcpyHostToDevice
    );
    if (err != cudaSuccess)
    {
        cudaFree(dPsi);
        cudaFree(dT);
        FatalErrorInFunction
            << "cudaMemcpy(psi) failed: " << cudaGetErrorString(err)
            << exit(FatalError);
    }

    err = cudaMemcpy(
        dT, &tInternal[0],
        nCells * sizeof(scalar),
        cudaMemcpyHostToDevice
    );
    if (err != cudaSuccess)
    {
        cudaFree(dPsi);
        cudaFree(dT);
        FatalErrorInFunction
            << "cudaMemcpy(T) failed: " << cudaGetErrorString(err)
            << exit(FatalError);
    }
}

// Launch kernels using dPsi, dT, nCells, and inertIndex.
// Free dPsi and dT when their owning solver/device-field object is destroyed.
