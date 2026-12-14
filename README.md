# Aseis

Classic earthquake seismology programs (Hypoinverse, NonLinLoc, GrowClust, HypoDD and HASH) rewritten in Rust and run from Python on ObsPy catalogs.

> [!WARNING]
> Aseis is highly experimental. It is an agent-driven port of popular earthquake seismology software to Rust with a Python interface. The ports are tested against the original programs, but expect bugs and breaking changes, and check results against the originals before relying on them.

`Aseis` is the (A)gentic (S)eismic (E)nvironment (I)ncluding (S)kills.

## Install

```bash
pip install "aseis>=0.1"
```

Aseis needs Python 3.14 or newer. Wheels include the compiled code; the original programs are not needed.

## Example

```python
import aseis.hypoinverse
from aseis import examples

ex = examples.load()  # 12 synthetic events, 16 stations, a 1D model
located = aseis.hypoinverse.locate(ex.catalog, ex.inventory, ex.model)
depth = located[0].preferred_origin().depth / 1000
print(f"depth {depth:.2f} km (true {ex.truth.depth_km[0]:.2f} km)")
```

## Programs

| Program | Adds to the catalog | Docs |
|---|---|---|
| Hypoinverse | absolute locations in 1D layered models | [aseis.hypoinverse](https://seisbrain.github.io/aseis/user-guide/hypoinverse.html) |
| NonLinLoc | probabilistic locations with full uncertainty | [aseis.nonlinloc](https://seisbrain.github.io/aseis/user-guide/nonlinloc.html) |
| GrowClust | relative relocations by hierarchical clustering | [aseis.growclust](https://seisbrain.github.io/aseis/user-guide/growclust.html) |
| HypoDD | double-difference relative relocations | [aseis.hypodd](https://seisbrain.github.io/aseis/user-guide/hypodd.html) |
| HASH | focal mechanisms from P polarities and S/P ratios | [aseis.hash](https://seisbrain.github.io/aseis/user-guide/hash.html) |

## Documentation

https://seisbrain.github.io/aseis/

## License

Aseis is licensed under the GNU General Public License v3.0. See [LICENSE](https://github.com/seisbrain/aseis/blob/main/LICENSE).
