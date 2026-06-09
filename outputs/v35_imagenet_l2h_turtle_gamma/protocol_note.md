# Protocol note

- Frozen features: separate DINOv2 and CLIP-ViT/L14 sample-memory cache responses, row-normalized then averaged.
- Grid: 1, 2, 3, 5, 7, 10, 15, 20.
- Selection: held-out flat ImageNet-1K cache leaf accuracy; semantic references are evaluation-only.
- Cache-L2H(P), Cache-L2H(logP), Raw, Log-Lift, Confusion-Cache, and DCH are recomputed per gamma.
- Centroid Linkage and Confusion-Centroid are gamma-independent and are carried over unchanged.
- The task listed Confusion-Centroid as gamma-dependent, but its centroid prediction/confusion definition contains no cache sharpness.
- L2H-TURTLE uses seed 0 because five seeds are substantially more expensive.
