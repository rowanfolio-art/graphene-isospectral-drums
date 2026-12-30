# Can You Hear the Shape of a Graphene Molecule?

**Explicit Infinite Families of Simply-Connected Laplacian-Cospectral Benzenoids via Edge-Bisecting Sunada Transplantation and an Exhaustive Census up to Eleven Hexagons**

<p align="center">
  <img src="paper/figures/fig1_sunada_h55_drums.svg" alt="Minimal 55-hexagon Sunada Graphene Drums (C203H95)" width="94%"/>
</p>

## Highlights

1. **540× Expanded Exact Census ($h \le 11$, $179{,}701$ Simply-Connected Benzenoids):**
   Extending Jäntschi (*Mathematics* 2026, 14(20), 3777; $h \le 7$, 333 polyhexes) to all $179{,}701$ hole-free planar benzenoids (OEIS `A018190`) up to $h = 11$ plus $84{,}616$ targeted structures for $12 \le h \le 22$:
   - Exposes a **hole-isomorphism pitfall** in uncurated `A000228` polyhex sets: at $h = 10$, four pairs of distinct single-hole polyhexes share strictly isomorphic carbon skeleton graphs.
   - Maps exact first-degeneracy thresholds on hole-free benzenoids: `Vertex-Szeged` at $h=6$ ($\mathrm{C}_{24}\mathrm{H}_{14}$); `Vertex Distance-Sum`, `All-Pair PI`, and `Adjacency Spectrum` at $h=9$ (including a 6-way distance collision $\mathrm{C}_{34}\mathrm{H}_{18}$ and Babić's unique $\mathrm{C}_{33}\mathrm{H}_{17}$ pair).
   - Certifies **zero collisions** across all $179{,}701$ hole-free benzenoids ($h \le 11$) for **Laplacian ($\phi_L$), Signless Laplacian ($\phi_Q$), Distance ($\phi_D$), Harary ($\phi_H$), Matching ($\mu$)**, and **1-WL** (the expressive ceiling of standard message-passing molecular GNNs).

2. **Edge-Bisecting Sunada Transplantation Theorem (Infinite Families of Graphene Drums):**
   Using three $60^\circ$ bond-bisecting mirror axes on the hexagonal lattice and dual $\mathrm{GL}(3,\mathbb{F}_2)$ Fano spanning trees, we construct explicit infinite families of non-isomorphic, simply-connected planar benzenoid hydrocarbons sharing identical $\phi_L$ and $\phi_Q$ via the exact integer intertwining identity:
   $$(T \otimes I_{m_K})\, L(G_1) = L(G_2)\, (T \otimes I_{m_K}), \qquad \det(T) = -32.$$

3. **Minimal Explicit $h = 55$ Witnesses:**
   - **5-Way Polynomial Collision ($\mathrm{C}_{203}\mathrm{H}_{95}$, $h=55$, $n=203$, $m=257$):** Simultaneously defeats $\phi_L$, $\phi_Q$, Vertex-Szeged, Edge-PI, and Diudea $\Theta$ ($Kf = 193{,}813.720286$, $\log_{10}\tau = 41.756296$).
   - **Balanced Closed-Shell Kekuléan Drums ($\mathrm{C}_{210}\mathrm{H}_{102}$, $h=55$, $105{:}105$ bipartition):** Simultaneously defeats $\phi_L$, $\phi_Q$, Edge-PI, and $\Theta$, and shares the exact Kekulé structure count $K(A) = K(B) = 31^7 = 27{,}512{,}614{,}111$.

---

## Quick Independent Verification (~14 seconds)

Requires only **Python 3.9+** and **NumPy** (`pip install -r requirements.txt`). The independent audit script imports **zero code** from `src/` and re-verifies graph non-isomorphism, exact integer Faddeev–LeVerrier polynomials ($h \le 12$), 3-prime exact Hessenberg characteristic polynomials ($h = 55$), and physical spectral observables:

```bash
python verify/run_full_audit.py
```

Expected output:
```text
[PASS] h6_min_szeged_nohole: C24H14 | matched=['szeged_v', 'pi_edge', 'theta_qoc', 'wiener_poly']
[PASS] h9_unique_adj_cospectral_nohole: C33H17 | matched=['adj_char']
[PASS] h9_6way_distance_joint_nohole: C34H18 | matched=['vds_p04', 'szeged_v', 'pi_edge', 'pi_pair', 'theta_qoc', 'wiener_poly']
[PASS] h12_adj_cospectral_n41_nohole: C41H19 | matched=['adj_char']
[PASS] h55_min_5way_sunada_graphene_drum: C203H95 (h=55) | matched=['lap_char', 'pi_edge', 'slap_char', 'szeged_v', 'theta_qoc'] | Kf=193813.720286 vs 193813.720286 | log10(trees)=41.756296
[PASS] h55_even_carbon_sunada_graphene_drum: C210H102 (h=55) | matched=['lap_char', 'pi_edge', 'slap_char', 'theta_qoc'] | Kf=218318.446933 vs 218318.446933 | bipartite=[105, 105]

ALL 6 INDEPENDENT EXACT AUDITS PASSED 100%
```

To regenerate the full census and Sunada minimization from scratch:
```bash
python src/enum_polyhex.py                  # Calibrate OEIS A000228 & A018190 up to h=10
python src/scan_benzenoids.py 10            # Full census h=4..10
python src/hunt_h11_and_beyond.py 11        # Full h=10 matching + h=11 spectral & 1-WL census
python src/minimize_graphene_drum.py        # Exhaustive L=7 Sunada drum minimization + Fano matrix proof
```

---

## Repository Structure

```text
├── paper/
│   ├── manuscript.tex                      # Ready-to-compile LaTeX manuscript (arXiv / journal compatible)
│   ├── references.bib                      # Verified BibTeX bibliography
│   ├── arxiv_submission.zip                # Direct upload bundle for arXiv / Overleaf
│   └── figures/                            # Publication-grade vector PDF, SVG, and PNG figures
├── src/                                    # Polyhex enumerator, 24-core census, and Sunada constructor
├── verify/                                 # Independent zero-floating-point verification suite
└── results/                                # Exact JSON certificates and interactive HTML report
```

## Paper Compilation (Overleaf / Local TeX Live)

Upload `paper/arxiv_submission.zip` directly to **Overleaf** or **arXiv**, or compile locally:
```bash
cd paper
pdflatex manuscript.tex && bibtex manuscript && pdflatex manuscript.tex && pdflatex manuscript.tex
```

## License

MIT License — see [LICENSE](LICENSE).
