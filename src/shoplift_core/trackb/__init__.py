"""Track B (Phase 5): pretrained person-centred streams, fused late.

frames   decode the original clips at the cached frame times and cut the person tube at
         full resolution, in three variants: 'gray' (the person only, black and white),
         'rgb' (the person only, in colour) and 'shop' (the empty shop through the same
         tube windows: a control that must score near 0.5)
encoders frozen pretrained video encoders (V-JEPA 2 ViT-L, VideoMAE-B Kinetics) -> tokens
pose     YOLO26 pose on the full frame, the skeleton of the tube's person, normalised
extract  one pass over the clips (one process per GPU) writing features and skeletons
heads    linear and attentive probes on frozen features, a small pose network
evaluate the paired-recording folds of splits_v3.json, fusion, comparison with Track A
"""
