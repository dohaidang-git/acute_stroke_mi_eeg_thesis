# P2 and P3 method note

P2 is Fisher Geodesic Minimum Distance to Mean. For each outer fold, 8--30 Hz preprocessing and covariance estimation are fit on training subjects. FgMDM uses supervised Fisher Geodesic Discriminant Analysis in tangent space then Riemannian minimum-distance-to-mean. OAS versus Ledoit-Wolf is selected in grouped inner CV.

P3 is a compact implementation inspired by TWFB+DGFMDM. It searches seven one-second time windows and five frequency bands. Filtering, scaling, covariance estimation, FgMDM fitting, and selection all occur inside grouped inner subject CV. The held-out subject is transformed once only after selection.

P3 is named `TWFB+FgMDM`, not `TWFB+DGFMDM`, because the article does not disclose sufficient details for a faithful reproduction of local tangent-space arrangement and DGF.

## Algorithms currently included

- Tangent-space covariance features + balanced Logistic Regression: A anatomical left/right, B paretic/non-paretic, C paretic-oriented reflected layout.
- CSP + shrinkage LDA: A, B and C variants.
- Filter-bank CSP + balanced SVM: A variant.
- Riemannian MDM: A variant.
- FgMDM (FGDA + MDM): A variant.
- Compact TWFB + FgMDM: A variant; inner grouped-CV selects a time-window and one frequency band.
- Paretic-oriented subject-dependent tangent Logistic Regression diagnostic: explicitly non-LOSO and never an unseen-patient result.

All non-diagnostic conditions use nested LOSO. Dataset conversion source for P0 and P1 ICA sensitivity processing is included under `preprocessing/` but is not a classifier.
