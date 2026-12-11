"""Curated starter reference seed for canonical math monographs & DBs."""
# ruff: noqa: RUF001

from __future__ import annotations

from friendbot.search_refs import RefUnit

FRIEDL_PDF = (
    "https://friedl.app.uni-regensburg.de/papers/"
    "1t-total--algebraic-topology-3.5.-final-v2.pdf"
)
HATCHER_PDF = "https://pi.math.cornell.edu/~hatcher/AT/AT.pdf"
VAKIL_PDF = "https://math.stanford.edu/~vakil/216blog/FOAGnov1817public.pdf"
RIEHL_PDF = "https://emilyriehl.github.io/files/context.pdf"
KENNINGTON_URL = "http://www.geometry.org/tex/conc/dg.html"
GR_ARXIV = "https://arxiv.org/abs/math/0409584"
LEINSTER_ARXIV = "https://arxiv.org/abs/1612.09375"

STARTER_REF_UNITS: tuple[RefUnit, ...] = (
    # ── Kerodon (Jacob Lurie — ∞-categories & homotopy theory) ───────
    RefUnit(
        "kerodon:000E",
        "kerodon",
        "Kerodon (Lurie)",
        "tag",
        "000E",
        "Kan Complexes (Tag 000E)",
        "000E kan complex horn filling simplicial set",
        "A simplicial set S is a Kan complex if every horn Λⁿᵢ → S "
        "(0 ≤ i ≤ n, n > 0) extends to the standard n-simplex Δⁿ.",
        "Kerodon Tag 000E (Section 1.2.5)",
        "https://kerodon.net/tag/000E",
        license="Kerodon · Jacob Lurie",
    ),
    RefUnit(
        "kerodon:002N",
        "kerodon",
        "Kerodon (Lurie)",
        "tag",
        "002N",
        "∞-Categories / Quasicategories (Tag 002N)",
        "002N infinity category quasicategory inner horn",
        "An ∞-category is a simplicial set 𝒞 such that every inner horn "
        "Λⁿᵢ → 𝒞 (0 < i < n) admits an extension to Δⁿ.",
        "Kerodon Tag 002N (Definition 1.4.0.1)",
        "https://kerodon.net/tag/002N",
        license="Kerodon · Jacob Lurie",
    ),
    RefUnit(
        "kerodon:001W",
        "kerodon",
        "Kerodon (Lurie)",
        "tag",
        "001W",
        "Simplicial Nerve of a Category (Tag 001W)",
        "001W nerve simplicial nerve category",
        "The nerve N(𝒞) of a small category 𝒞 has n-simplices given by "
        "composable chains X₀ → X₁ → ⋯ → Xₙ; it is a Kan complex iff 𝒞 is a groupoid.",
        "Kerodon Tag 001W (Section 1.3.1)",
        "https://kerodon.net/tag/001W",
        license="Kerodon · Jacob Lurie",
    ),
    RefUnit(
        "kerodon:00Z7",
        "kerodon",
        "Kerodon (Lurie)",
        "tag",
        "00Z7",
        "Cartesian Fibrations (Tag 00Z7)",
        "00Z7 cartesian fibration cocartesian grothendieck",
        "An inner fibration U: ℰ → 𝒞 of ∞-categories is a Cartesian fibration "
        "if every edge in 𝒞 admits a U-Cartesian lift with specified target.",
        "Kerodon Tag 00Z7 (Chapter 5)",
        "https://kerodon.net/tag/00Z7",
        license="Kerodon · Jacob Lurie",
    ),
    RefUnit(
        "kerodon:02Z0",
        "kerodon",
        "Kerodon (Lurie)",
        "tag",
        "02Z0",
        "Kan Extensions in ∞-Categories (Tag 02Z0)",
        "02Z0 kan extension left right infinity category",
        "Pointwise left and right Kan extensions of functors between "
        "∞-categories characterized via slice colimits and limits.",
        "Kerodon Tag 02Z0 (Section 7.3)",
        "https://kerodon.net/tag/02Z0",
        license="Kerodon · Jacob Lurie",
    ),
    # ── Stefan Friedl — Algebraic Topology (Uni Regensburg) ──────────
    RefUnit(
        "friedl:svk",
        "friedl",
        "Friedl (Algebraic Topology)",
        "theorem",
        "Thm. 9.1",
        "Seifert–van Kampen Theorem",
        "seifert van kampen fundamental group pushout amalgamated product",
        "If X = U ∪ V with U, V open and U, V, U ∩ V path-connected, then "
        "π₁(X, x₀) ≅ π₁(U, x₀) *_{π₁(U∩V, x₀)} π₁(V, x₀).",
        "Friedl, Algebraic Topology, Seifert–van Kampen",
        f"{FRIEDL_PDF}#page=130",
        page_num=130,
        license="Stefan Friedl (public PDF)",
    ),
    RefUnit(
        "friedl:excision",
        "friedl",
        "Friedl (Algebraic Topology)",
        "theorem",
        "Thm. 25.1",
        "Excision Theorem for Singular Homology",
        "excision theorem singular homology relative homology",
        "If Z ⊆ A ⊆ X with cl(Z) ⊆ int(A), the inclusion (X \\ Z, A \\ Z) ↪ "
        "(X, A) induces isomorphisms Hₙ(X \\ Z, A \\ Z) ≅ Hₙ(X, A) for all n.",
        "Friedl, Algebraic Topology, Excision Theorem",
        f"{FRIEDL_PDF}#page=345",
        page_num=345,
        license="Stefan Friedl (public PDF)",
    ),
    RefUnit(
        "friedl:mayer-vietoris",
        "friedl",
        "Friedl (Algebraic Topology)",
        "theorem",
        "Thm. 27.1",
        "Mayer–Vietoris Long Exact Sequence",
        "mayer vietoris long exact sequence homology",
        "For X = int(A) ∪ int(B), there is a natural long exact sequence "
        "⋯ → Hₙ(A ∩ B) → Hₙ(A) ⊕ Hₙ(B) → Hₙ(X) → Hₙ₋₁(A ∩ B) → ⋯.",
        "Friedl, Algebraic Topology, Mayer–Vietoris Sequence",
        f"{FRIEDL_PDF}#page=380",
        page_num=380,
        license="Stefan Friedl (public PDF)",
    ),
    RefUnit(
        "friedl:poincare-duality",
        "friedl",
        "Friedl (Algebraic Topology)",
        "theorem",
        "Thm. 56.1",
        "Poincaré Duality",
        "poincare duality oriented manifold cap product fundamental class",
        "For a closed, connected, oriented n-manifold M with fundamental "
        "class [M] ∈ Hₙ(M; ℤ), − ∩ [M]: Hᵏ(M; ℤ) → Hₙ₋ₖ(M; ℤ) is an isomorphism.",
        "Friedl, Algebraic Topology, Poincaré Duality",
        f"{FRIEDL_PDF}#page=790",
        page_num=790,
        license="Stefan Friedl (public PDF)",
    ),
    # ── Gabber-Ramero — Foundations for Almost Ring Theory (arXiv) ───
    RefUnit(
        "gabber_ramero:almost-setup",
        "gabber_ramero",
        "Gabber–Ramero (Almost Ring Theory)",
        "definition",
        "Def. 2.1.1",
        "Basic Setup & Almost Modules",
        "almost ring almost module basic setup ideal m^2 = m",
        "A basic setup is a pair (V, 𝔪) where V is a ring and 𝔪 ⊆ V is an "
        "ideal with 𝔪² = 𝔪 (and 𝔪 ⊗_V 𝔪 flat). The category Vᵃ-Mod is the "
        "quotient V-Mod / Σ of V-modules modulo 𝔪-torsion (almost zero) modules.",
        "Gabber–Ramero, Foundations for Almost Ring Theory (arXiv:math/0409584)",
        GR_ARXIV,
        license="arXiv:math/0409584 · Gabber–Ramero",
    ),
    RefUnit(
        "gabber_ramero:almost-etale",
        "gabber_ramero",
        "Gabber–Ramero (Almost Ring Theory)",
        "definition",
        "Def. 3.1.1",
        "Almost Étale & Almost Unramified Extensions",
        "almost etale almost unramified almost finitely generated almost purity",
        "A morphism A → B of Vᵃ-algebras is almost unramified if B is almost "
        "projective as a (B ⊗_A B)ᵃ-module, and almost étale if it is also flat. "
        "Central to Faltings' Almost Purity Theorem and perfectoid spaces.",
        "Gabber–Ramero, Foundations for Almost Ring Theory (arXiv:math/0409584)",
        GR_ARXIV,
        license="arXiv:math/0409584 · Gabber–Ramero",
    ),
    RefUnit(
        "gabber_ramero:almost-fg",
        "gabber_ramero",
        "Gabber–Ramero (Almost Ring Theory)",
        "definition",
        "Def. 2.3.8",
        "Almost Finitely Generated & Uniformly Almost Finitely Generated",
        "almost finitely generated almost finitely presented module",
        "A Vᵃ-module M is almost finitely generated if for every finitely "
        "generated ideal 𝔪₀ ⊆ 𝔪 there exists a finitely generated submodule "
        "N ⊆ M with 𝔪₀·M ⊆ N.",
        "Gabber–Ramero, Foundations for Almost Ring Theory (arXiv:math/0409584)",
        GR_ARXIV,
        license="arXiv:math/0409584 · Gabber–Ramero",
    ),
    # ── Alan U. Kennington — Differential Geometry Reconstructed ─────
    RefUnit(
        "kennington:manifold",
        "kennington",
        "Kennington (Diff. Geom. Reconstructed)",
        "definition",
        "Ch. 11",
        "Differentiable Manifolds & Atlases (Kennington)",
        "smooth manifold atlas chart tangent bundle differential geometry",
        "Constructive, logically rigorous development of Cᵏ manifolds, "
        "tangent spaces via derivations/curves, and bundles (see official TOC; "
        "source marks noarchive, so only metadata & canonical pointer are indexed).",
        "Kennington, Differential Geometry Reconstructed",
        KENNINGTON_URL,
        license="Alan U. Kennington (link-only, respects noarchive)",
    ),
    RefUnit(
        "kennington:connection",
        "kennington",
        "Kennington (Diff. Geom. Reconstructed)",
        "definition",
        "Ch. 16",
        "Affine Connections, Torsion, Curvature & Levi-Civita",
        "affine connection covariant derivative levi-civita riemann curvature torsion",
        "Systematic reconstruction of covariant derivatives, parallel "
        "transport, Riemann curvature tensor, Bianchi identities, and the "
        "fundamental theorem of Riemannian geometry (Levi-Civita connection).",
        "Kennington, Differential Geometry Reconstructed",
        KENNINGTON_URL,
        license="Alan U. Kennington (link-only, respects noarchive)",
    ),
    RefUnit(
        "kennington:stokes",
        "kennington",
        "Kennington (Diff. Geom. Reconstructed)",
        "theorem",
        "Ch. 15",
        "Exterior Derivative & Generalized Stokes' Theorem",
        "stokes theorem exterior derivative differential form de rham",
        "For an oriented smooth n-manifold M with boundary ∂M and compactly "
        "supported (n-1)-form ω, ∫_M dω = ∫_{∂M} ω.",
        "Kennington, Differential Geometry Reconstructed",
        KENNINGTON_URL,
        license="Alan U. Kennington (link-only, respects noarchive)",
    ),
    # ── Allen Hatcher — Algebraic Topology ───────────────────────────
    RefUnit(
        "hatcher:covering",
        "hatcher",
        "Hatcher (Algebraic Topology)",
        "theorem",
        "Thm. 1.38",
        "Galois Correspondence for Covering Spaces",
        "covering space classification universal cover deck transformation",
        "For a path-connected, locally path-connected, semilocally simply-"
        "connected space X, connected covering spaces correspond bijectively "
        "to conjugacy classes of subgroups of π₁(X, x₀).",
        "Hatcher, Algebraic Topology, Thm. 1.38, p. 67",
        f"{HATCHER_PDF}#page=76",
        page_num=76,
        license="Allen Hatcher (public PDF)",
    ),
    RefUnit(
        "hatcher:cellular-approx",
        "hatcher",
        "Hatcher (Algebraic Topology)",
        "theorem",
        "Thm. 4.8",
        "Cellular Approximation Theorem",
        "cellular approximation cw complex homotopy",
        "Every continuous map f: X → Y between CW complexes is homotopic to "
        "a cellular map (mapping each n-skeleton Xⁿ into Yⁿ).",
        "Hatcher, Algebraic Topology, Thm. 4.8, p. 349",
        f"{HATCHER_PDF}#page=358",
        page_num=358,
        license="Allen Hatcher (public PDF)",
    ),
    RefUnit(
        "hatcher:serre-ss",
        "hatcher",
        "Hatcher (Algebraic Topology)",
        "theorem",
        "Serre SS",
        "Serre Spectral Sequence of a Fibration",
        "serre spectral sequence fibration fiber cohomology homology",
        "For a fibration F → E → B with B path-connected, there is a first-"
        "quadrant spectral sequence E²_{p,q} = H_p(B; ℋ_q(F)) ⇒ H_{p+q}(E).",
        "Hatcher, Spectral Sequences in Algebraic Topology",
        "https://pi.math.cornell.edu/~hatcher/SSAT/SSch1.pdf",
        license="Allen Hatcher (public PDF)",
    ),
    # ── Ravi Vakil — The Rising Sea (FOAG) ───────────────────────────
    RefUnit(
        "vakil:valuative",
        "vakil",
        "Vakil (The Rising Sea)",
        "theorem",
        "Thm. 12.7.2",
        "Valuative Criteria of Separatedness and Properness",
        "valuative criterion separated proper discrete valuation ring scheme",
        "A quasi-separated morphism f: X → Y of finite type is separated "
        "(resp. proper) iff every diagram Spec(K) → X over Spec(R) → Y for "
        "a valuation ring R admits at most one (resp. a unique) lift Spec(R) → X.",
        "Vakil, The Rising Sea (FOAG), Valuative Criteria",
        f"{VAKIL_PDF}#page=346",
        page_num=346,
        license="Ravi Vakil (public PDF)",
    ),
    RefUnit(
        "vakil:riemann-roch",
        "vakil",
        "Vakil (The Rising Sea)",
        "theorem",
        "Thm. 18.4.1",
        "Riemann–Roch Theorem for Smooth Curves",
        "riemann roch curve genus canonical divisor euler characteristic",
        "For a line bundle ℒ on a smooth projective curve C of genus g over "
        "k, χ(C, ℒ) = deg(ℒ) + 1 - g; h⁰(ℒ) - h⁰(ω_C ⊗ ℒ⁻¹) = deg(ℒ) + 1 - g.",
        "Vakil, The Rising Sea (FOAG), Riemann–Roch",
        f"{VAKIL_PDF}#page=480",
        page_num=480,
        license="Ravi Vakil (public PDF)",
    ),
    # ── Emily Riehl — Category Theory in Context ─────────────────────
    RefUnit(
        "riehl:yoneda",
        "riehl",
        "Riehl (Category Theory in Context)",
        "theorem",
        "Thm. 2.2.4",
        "Yoneda Lemma",
        "yoneda lemma representable functor natural transformation embedding",
        "For any locally small category 𝒞, object c ∈ 𝒞, and functor "
        "F: 𝒞 → Set, Nat(𝒞(c, −), F) ≅ F(c) naturally in both c and F; "
        "in particular the Yoneda embedding y: 𝒞 ↪ Set^{𝒞ᵒᵖ} is fully faithful.",
        "Riehl, Category Theory in Context, Thm. 2.2.4, p. 57",
        f"{RIEHL_PDF}#page=75",
        page_num=75,
        license="Emily Riehl (public PDF)",
    ),
    RefUnit(
        "riehl:beck-monadicity",
        "riehl",
        "Riehl (Category Theory in Context)",
        "theorem",
        "Thm. 5.5.1",
        "Beck's Monadicity Theorem",
        "beck monadicity monad barrick split coequalizer adjunction",
        "A right adjoint U: 𝒟 → 𝒞 is monadic iff U reflects isomorphisms "
        "and 𝒟 has (and U preserves) coequalizers of U-split parallel pairs.",
        "Riehl, Category Theory in Context, Thm. 5.5.1, p. 173",
        f"{RIEHL_PDF}#page=191",
        page_num=191,
        license="Emily Riehl (public PDF)",
    ),
    # ── Tom Leinster — Basic Category Theory (arXiv) ─────────────────
    RefUnit(
        "leinster:adjoint-functor",
        "leinster",
        "Leinster (Basic Category Theory)",
        "theorem",
        "Thm. 6.3.10",
        "Freyd's General Adjoint Functor Theorem",
        "general adjoint functor theorem solution set condition limits",
        "A functor G: ℬ → 𝒜 from a complete locally small category ℬ has a "
        "left adjoint iff G preserves all small limits and satisfies the "
        "solution set condition.",
        "Leinster, Basic Category Theory (arXiv:1612.09375)",
        LEINSTER_ARXIV,
        license="arXiv:1612.09375 · Tom Leinster",
    ),
    # ── J. S. Milne — Course Notes ───────────────────────────────────
    RefUnit(
        "milne:galois",
        "milne",
        "J. S. Milne (Course Notes)",
        "theorem",
        "FTGT",
        "Fundamental Theorem of Galois Theory",
        "galois theory field extension normal separable intermediate subfield",
        "For a finite Galois extension E/F with Galois group G = Gal(E/F), "
        "H ↦ E^H and M ↦ Gal(E/M) give an inclusion-reversing bijection "
        "between subgroups of G and intermediate fields F ⊆ M ⊆ E.",
        "Milne, Fields and Galois Theory, Ch. 3",
        "https://www.jmilne.org/math/CourseNotes/FT.pdf",
        license="J. S. Milne (public notes)",
    ),
    RefUnit(
        "milne:cft",
        "milne",
        "J. S. Milne (Course Notes)",
        "theorem",
        "Artin Reciprocity",
        "Artin Reciprocity Law (Global Class Field Theory)",
        "artin reciprocity class field theory idele abelian extension",
        "For a global field K, the Artin map induces an isomorphism from the "
        "idele class group C_K / N_{L/K}(C_L) onto Gal(L/K) for every finite "
        "abelian extension L/K.",
        "Milne, Class Field Theory, Ch. V",
        "https://www.jmilne.org/math/CourseNotes/CFT.pdf",
        license="J. S. Milne (public notes)",
    ),
    RefUnit(
        "milne:shimura",
        "milne",
        "J. S. Milne (Introduction to Shimura Varieties)",
        "definition",
        "Shimura Datum",
        "Shimura Varieties & Shimura Data (Milne)",
        "shimura variety shimura datum reductive group hermitian symmetric domain "
        "canonical model reflex field",
        "A Shimura datum (G, X) consists of a reductive group G over ℚ and a "
        "G(ℝ)-conjugacy class X of homomorphisms h: 𝕊 → G_ℝ satisfying Deligne's "
        "axioms (SV1-SV3). For compact open K ⊆ G(𝔸_f), Sh_K(G, X) = "
        "G(ℚ) \\ X × G(𝔸_f) / K admits a canonical model over its "
        "reflex field E(G, X).",
        "Milne, Introduction to Shimura Varieties (svi.pdf)",
        "https://www.jmilne.org/math/xnotes/svi.pdf",
        license="J. S. Milne (public notes)",
    ),
    RefUnit(
        "milne:abelian-varieties",
        "milne",
        "J. S. Milne (Abelian Varieties)",
        "definition",
        "Abelian Variety",
        "Abelian Varieties, Duals & Polarizations (Milne)",
        "abelian variety polarization dual abelian variety isogeny tate module",
        "A complete connected group variety A over a field k (automatically "
        "commutative and projective). Covers dual abelian varieties, Weil "
        "pairings, Tate modules, endomorphism algebras, and complex tori.",
        "Milne, Abelian Varieties (AV.pdf)",
        "https://www.jmilne.org/math/CourseNotes/AV.pdf",
        license="J. S. Milne (public notes)",
    ),
    RefUnit(
        "milne:etale-cohomology",
        "milne",
        "J. S. Milne (Lectures on Étale Cohomology)",
        "theorem",
        "Étale Cohomology",
        "Lectures on Étale Cohomology & Weil Conjectures (Milne)",
        "etale cohomology weil conjectures smooth base change proper base change",
        "Comprehensive introduction to the étale site, étale cohomology of "
        "curves and varieties, proper and smooth base change, Poincaré duality, "
        "and Grothendieck's approach to the Weil conjectures.",
        "Milne, Lectures on Étale Cohomology (LEC.pdf)",
        "https://www.jmilne.org/math/CourseNotes/LEC.pdf",
        license="J. S. Milne (public notes)",
    ),
    RefUnit(
        "milne:modular-forms",
        "milne",
        "J. S. Milne (Modular Functions and Modular Forms)",
        "definition",
        "Modular Forms",
        "Modular Functions, Modular Forms & Hecke Operators (Milne)",
        "modular form hecke operator cusp form eisenstein series modular curve",
        "Classical theory of modular curves Y(Γ), modular forms of weight k, "
        "Hecke operators, Petersson inner product, and L-functions.",
        "Milne, Modular Functions and Modular Forms (MF.pdf)",
        "https://www.jmilne.org/math/CourseNotes/MF.pdf",
        license="J. S. Milne (public notes)",
    ),
    RefUnit(
        "milne:reductive-groups",
        "milne",
        "J. S. Milne (Reductive Groups & Algebraic Groups)",
        "definition",
        "Reductive Group",
        "Reductive Groups, Root Data & Algebraic Groups (Milne)",
        "reductive group root datum borel subgroup parabolic algebraic group",
        "Split reductive groups over arbitrary fields classified by root data "
        "(X*, Φ, X_*, Φ∨), Borel/parabolic subgroups, and representation theory.",
        "Milne, Reductive Groups (RG.pdf)",
        "https://www.jmilne.org/math/CourseNotes/RG.pdf",
        license="J. S. Milne (public notes)",
    ),
    RefUnit(
        "milne:motives",
        "milne",
        "J. S. Milne (Motives)",
        "definition",
        "Motives",
        "Pure Motives, Tannakian Categories & Standard Conjectures (Milne)",
        "motive pure motive tannakian category standard conjectures hodge tate",
        "Construction of categories of pure motives via algebraic cycles, "
        "motivic Galois groups, and connections to Shimura varieties & "
        "Hodge/Tate conjectures.",
        "Milne, Motives - Grothendieck's Dream (MOT.pdf)",
        "https://www.jmilne.org/math/xnotes/MOT.pdf",
        license="J. S. Milne (public notes)",
    ),
    # ── HoTT Book & 1Lab ─────────────────────────────────────────────
    RefUnit(
        "hott:univalence",
        "hott",
        "HoTT Book",
        "axiom",
        "Axiom 2.10.3",
        "Univalence Axiom (HoTT)",
        "univalence axiom homotopy type theory equivalence identity path",
        "For any universe 𝒰 and types A, B : 𝒰, the canonical map "
        "idtoeqv: (A =_𝒰 B) → (A ≃ B) is an equivalence of types.",
        "HoTT Book, Section 2.10",
        "https://homotopytypetheory.org/book/",
        license="CC-BY-SA · HoTT Book",
    ),
    RefUnit(
        "1lab:cubical",
        "1lab",
        "1Lab",
        "definition",
        "1Lab",
        "Cubical Type Theory & Path Types (1Lab)",
        "cubical type theory path type interval hcomp univalent",
        "Formalized HoTT library in Cubical Agda where path types are "
        "functions from the interval I, giving computational univalence and "
        "higher inductive types.",
        "1Lab (Formalized Mathematics in Cubical Agda)",
        "https://1lab.dev/",
        license="MIT · 1Lab",
    ),
    # ── Evan Chen — Napkin & Open Logic Project ──────────────────────
    RefUnit(
        "napkin:artin-wedderburn",
        "napkin",
        "Evan Chen (Napkin)",
        "theorem",
        "Artin–Wedderburn",
        "Artin–Wedderburn Theorem",
        "artin wedderburn semisimple ring matrix division algebra",
        "Every semisimple ring R is isomorphic to a finite direct product of "
        "matrix rings M_{nᵢ}(Dᵢ) over division rings Dᵢ (unique up to permutation).",
        "Evan Chen, An Infinitely Large Napkin",
        "https://web.evanchen.cc/napkin.html",
        license="CC-BY-SA · Evan Chen",
    ),
    RefUnit(
        "openlogic:incompleteness",
        "openlogic",
        "Open Logic Project",
        "theorem",
        "Gödel I",
        "Gödel's First Incompleteness Theorem",
        "godel incompleteness first order arithmetic undecidable diagonal lemma",
        "Any consistent, recursively axiomatizable theory T capable of "
        "representing basic arithmetic (Robinson's Q) contains a sentence G_T "
        "such that neither G_T nor ¬G_T is provable in T.",
        "Open Logic Project, Incompleteness and Computability",
        "https://openlogicproject.org/",
        license="CC-BY-4.0 · Open Logic Project",
    ),
    # ── KnotInfo (Low-Dimensional Topology) ──────────────────────────
    RefUnit(
        "knotinfo:3_1",
        "knotinfo",
        "KnotInfo",
        "knot",
        "3_1",
        "Knot 3_1 (Trefoil Knot)",
        "3_1 trefoil knot torus knot (2,3)",
        "**Crossings:** `3` · **3-genus:** `1` · **Unknotting #:** `1` · "
        "**Alexander:** `t - 1 + t⁻¹` · **Jones:** `t + t³ - t⁴` · "
        "Simplest nontrivial knot (torus knot T(2,3), chiral).",
        "KnotInfo `3_1` (Trefoil)",
        "https://knotinfo.math.indiana.edu/descriptions/3_1.html",
        license="KnotInfo / Livingston–Moore",
    ),
    RefUnit(
        "knotinfo:4_1",
        "knotinfo",
        "KnotInfo",
        "knot",
        "4_1",
        "Knot 4_1 (Figure-Eight Knot)",
        "4_1 figure eight figure-eight knot hyperbolic amphicheiral",
        "**Crossings:** `4` · **3-genus:** `1` · **Unknotting #:** `1` · "
        "**Hyperbolic vol:** `2.0298832128` · **Alexander:** `-t + 3 - t⁻¹` · "
        "**Jones:** `t⁻² - t⁻¹ + 1 - t + t²` · Simplest hyperbolic knot.",
        "KnotInfo `4_1` (Figure-Eight)",
        "https://knotinfo.math.indiana.edu/descriptions/4_1.html",
        license="KnotInfo / Livingston–Moore",
    ),
    RefUnit(
        "knotinfo:5_1",
        "knotinfo",
        "KnotInfo",
        "knot",
        "5_1",
        "Knot 5_1 (Cinquefoil / Solomon's Seal Knot)",
        "5_1 cinquefoil torus knot (2,5)",
        "**Crossings:** `5` · **3-genus:** `2` · **Unknotting #:** `2` · "
        "**Alexander:** `t² - t + 1 - t⁻¹ + t⁻²` · Torus knot T(2,5).",
        "KnotInfo `5_1` (Cinquefoil)",
        "https://knotinfo.math.indiana.edu/descriptions/5_1.html",
        license="KnotInfo / Livingston–Moore",
    ),
    RefUnit(
        "knotinfo:8_19",
        "knotinfo",
        "KnotInfo",
        "knot",
        "8_19",
        "Knot 8_19 (First Non-Alternating Knot, T(3,4))",
        "8_19 non-alternating torus knot (3,4)",
        "**Crossings:** `8` · **3-genus:** `3` · **Unknotting #:** `3` · "
        "Smallest crossing number non-alternating prime knot; torus knot T(3,4).",
        "KnotInfo `8_19`",
        "https://knotinfo.math.indiana.edu/descriptions/8_19.html",
        license="KnotInfo / Livingston–Moore",
    ),
    # ── Encyclopedia of Triangle Centers (Clark Kimberling) ──────────
    RefUnit(
        "etc:X(1)",
        "etc",
        "Encyclopedia of Triangle Centers",
        "center",
        "X(1)",
        "X(1) = Incenter",
        "X(1) incenter angle bisector trilinear 1:1:1",
        "**Trilinears:** `1 : 1 : 1` · **Barycentrics:** `a : b : c` · "
        "Intersection of the three internal angle bisectors; center of the incircle.",
        "ETC X(1) (Incenter)",
        "https://faculty.evansville.edu/ck6/encyclopedia/ETC.html#X1",
        license="Clark Kimberling · ETC",
    ),
    RefUnit(
        "etc:X(2)",
        "etc",
        "Encyclopedia of Triangle Centers",
        "center",
        "X(2)",
        "X(2) = Centroid",
        "X(2) centroid median barycenter",
        "**Trilinears:** `1/a : 1/b : 1/c` · **Barycentrics:** `1 : 1 : 1` · "
        "Intersection of the three medians; lies on the Euler line.",
        "ETC X(2) (Centroid)",
        "https://faculty.evansville.edu/ck6/encyclopedia/ETC.html#X2",
        license="Clark Kimberling · ETC",
    ),
    RefUnit(
        "etc:X(3)",
        "etc",
        "Encyclopedia of Triangle Centers",
        "center",
        "X(3)",
        "X(3) = Circumcenter",
        "X(3) circumcenter perpendicular bisector circumcircle",
        "**Trilinears:** `cos A : cos B : cos C` · Intersection of the three "
        "perpendicular bisectors; center of the circumcircle on the Euler line.",
        "ETC X(3) (Circumcenter)",
        "https://faculty.evansville.edu/ck6/encyclopedia/ETC.html#X3",
        license="Clark Kimberling · ETC",
    ),
    RefUnit(
        "etc:X(4)",
        "etc",
        "Encyclopedia of Triangle Centers",
        "center",
        "X(4)",
        "X(4) = Orthocenter",
        "X(4) orthocenter altitude euler line",
        "**Trilinears:** `sec A : sec B : sec C` · Intersection of the three "
        "altitudes; isogonal conjugate of X(3) (Circumcenter) on the Euler line.",
        "ETC X(4) (Orthocenter)",
        "https://faculty.evansville.edu/ck6/encyclopedia/ETC.html#X4",
        license="Clark Kimberling · ETC",
    ),
    RefUnit(
        "etc:X(5)",
        "etc",
        "Encyclopedia of Triangle Centers",
        "center",
        "X(5)",
        "X(5) = Nine-Point Center",
        "X(5) nine point center feuerbach euler line",
        "**Trilinears:** `cos(B - C) : cos(C - A) : cos(A - B)` · Midpoint of "
        "X(3) and X(4); center of the nine-point (Feuerbach) circle.",
        "ETC X(5) (Nine-Point Center)",
        "https://faculty.evansville.edu/ck6/encyclopedia/ETC.html#X5",
        license="Clark Kimberling · ETC",
    ),
    RefUnit(
        "etc:X(6)",
        "etc",
        "Encyclopedia of Triangle Centers",
        "center",
        "X(6)",
        "X(6) = Symmedian Point (Lemoine Point)",
        "X(6) symmedian lemoine grebe point",
        "**Trilinears:** `a : b : c` · **Barycentrics:** `a² : b² : c²` · "
        "Isogonal conjugate of X(2); minimizes sum of squared distances to sides.",
        "ETC X(6) (Symmedian Point)",
        "https://faculty.evansville.edu/ck6/encyclopedia/ETC.html#X6",
        license="Clark Kimberling · ETC",
    ),
)
