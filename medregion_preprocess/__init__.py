"""Preprocessing pipeline for the MedRegion-CT port.

Five stages, mirroring the paper's flow but with VISTA-3D masks in place of
TotalSegmentator's:

1. ``vista3d``      -- run VISTA-3D on CT-RATE volumes, cache 127-class masks.
2. ``mask_merge``   -- merge to the region schema used by the model.
3. ``attributes``   -- volume / diameter / spatial location per region.
4. ``embed``        -- MedSigLIP-448 embeddings of the volume, cached to disk.
5. ``prompt_json``  -- assemble the per-scan prompt JSON the trainer reads.

Reference: ``paper/MedRegion-CT/preprocess/`` (gitignored).
"""
