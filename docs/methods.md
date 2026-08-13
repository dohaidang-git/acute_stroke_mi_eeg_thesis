# P2 and P3 method note

P2 is Fisher Geodesic Minimum Distance to Mean. For each outer fold, 8--30 Hz preprocessing and covariance estimation are fit on training subjects. FgMDM uses supervised Fisher Geodesic Discriminant Analysis in tangent space then Riemannian minimum-distance-to-mean. OAS versus Ledoit-Wolf is selected in grouped inner CV.

P3 is a compact implementation inspired by TWFB+DGFMDM. It searches seven one-second time windows and five frequency bands. Filtering, scaling, covariance estimation, FgMDM fitting, and selection all occur inside grouped inner subject CV. The held-out subject is transformed once only after selection.

P3 is named `TWFB+FgMDM`, not `TWFB+DGFMDM`, because the article does not disclose sufficient details for a faithful reproduction of local tangent-space arrangement and DGF.
