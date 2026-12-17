# RayTracerEHSS
A ray tracing algorithm that can calculate the collision cross section in a similar way to the exact hard sphere scattering method.

## <b> AI disclaimer: </b> 
<b>RayTracer was predominantly vibe coded using various Claude models </b>. This was mostly done because RayTracer was some idea I had on the train and thought it would be cool if it existed (that and I'm a hack and a fraud). However, since it became obvious during testing that RayTracer has legs to be useful, I've set up this repo with the idea maybe someone might want to use it

## Running RayTracer
RayTracer can be run using the following command:

```
./RayTracer (input coordinate file, either .pdb or .xyz) --orientations (default: 1000) --impacts (default: 400) --gas (He/N2 default He) --projectile-radius (default: determined by gas) --margin (default 3.0)          --sampling (default: quasi) --cg --cg-radius (default: derived radii) --radius-scale (default: 1.0) --hetatm --hydrogents --ccs
```
#### Inputs
RayTracer at the moment only accepts .pdb and .xyz files for proteins and small molecules respectively.

#### --orientations
Orientations is the number of different orientations the input coordinates have been rotated by and averaged across. 
Benchmark shows conversion around 1000 orientations.

#### --impacts
How man rays are used to sample CCS per orientation. 
Benchmark shows conversion around 400 impacts

#### --gas (He or N2)
Changes the atomic radii and the fraction of diffuse collisions.

#### --projectile-radius 
Adds to the collision radii, overriding the gas default (e.g. if you do Neon, you can run CCS in helium but set the radius to 0.54.

#### --sampling
There are two types of sampling used in RayTracer: "random", and "quasi".
"random"- uses a Monte Carlo method to generate the trajectories, will be pseudorandom and change across runs. This method of sampling, however, will give errors if needed.
"quasi"- uses a Fibonacci sphere to get beam trajectories (default)

#### --cg and --cg-radius
The --cg flag puts RayTracer into one-bead-per-residue coarse-grain mode, --cg-radius uses a fixed bead radius for all residues.

#### --hetatm and --hydrogens
Flags to factor in heteroatoms (e.g. sodium ions) and hydrogens in the pdbs

#### --ccs
This flag only shows the CCS value as the output (useful for scripting loops).

## Installation
I have provided the precompiled binary of RayTracer. However for users that want to compile it yourself and or FAFO-ing with the script. You must have rust/cargo installed (I recommend running RayTracer in WSL/Ubuntu). 
#### Binary not working?
If when you run the command you get a "permission denied" error, run the following command:
```
chmod +x RayTracer
```
This command will give reading commands to RayTracer to allow it to work.
#### Rust installation
```
curl --proto '=https' --tlslv1.2 -sSf https://sh.rustup.rs | sh
```
#### RayTracer installation
Once you have installed rust, run the following code to install and compile RayTracer (optional if you want to complie)
```
git clone https://github.com/Matthew-Venables-Student/RayTracerEHSS.git
cd RayTracer
cargo run --release
```

## Citations
<b>There is no current citation available for RayTracer</b>, this will be updated if there is ever a citable source for RayTracer. 
Chances are there will probably never be a paper on this given how heavily vibe-coded RayTracer is. 
There may be a chance that a published conference abstract may exist, but not a given. 
If you use RayTracer in published work, either cite the github and or cite the following papers I yoinked and twisted to make RayTracer:

- A.A. Shvartsburg , M.F. Jarrold (1996). An exact hard-spheres scattering model for the mobilities of polyatomic ions. *Chemical Physics Letters* 261, 86-91. doi: https://doi.org/10.1016/0009-2614(96)00941-4 
- Epstein, P. S. (1924). On the resistance experienced by spheres in their motion through gases. *Phys. Rev.* 23, 710–733. doi: https://doi.org/10.1103/PhysRev.23.710
- Li, M., Mulholland, G. W. & Zachariah, M. R. (2014). Understanding the mobility of nonspherical particles in the free molecular regime. *Phys. Rev. E* 89, 022112. doi: https://doi.org/10.1103/PhysRevE.89.022112
- Larriba, C. & Hogan, C. J. (2013). Free molecular collision cross section calculation methods for nanoparticles and complex ions with energy accommodation. *J. Comput. Phys.* 251, 344–363. doi: https://doi.org/10.1016/j.jcp.2013.05.038
- Larriba-Andaluz, C., Fernández-García, J., Ewing, M. A., Hogan, C. J. & Clemmer, D. E. (2015). Gas molecule scattering & ion mobility measurements for organic macro-ions in He versus N₂ environments. *Phys. Chem. Chem. Phys.* 17, 15019–15029. doi: https://doi.org/10.1039/C5CP01017A
- Siu, C.-K., Guo, Y., Saminathan, I. S., Hopkinson, A. C. & Siu, K. W. M. (2010). Optimization of parameters used in algorithms of ion-mobility calculation for conformational analyses. *J. Phys. Chem. B* 114, 1204–1212. doi: https://doi.org/10.1021/jp910858z
- Cauchy's surface-area formula: for a simple modern proof see Tsukerman, E. & Veomett, E. (2016), arXiv:1604.05815. doi: https://doi.org/10.48550/arXiv.1604.05815
