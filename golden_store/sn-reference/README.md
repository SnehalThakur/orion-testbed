# Study 2 reference for the start check X0a

`spec_hashes.json`: the expected `p2_reset.spec_hash` of every Deployment in namespace sn right after
`testbed/setup_sn.sh`, with the images pinned (`testbed/sn_image_pins.txt`).

How it was made (27 Dec 2026): the golden Deployment files of pilot session 1 (run 52064601664, artifact
`s2-pilot-s1-52064601664-1`) reproduce that pilot's own spec hashes exactly (checked), and both pilot sessions
gave identical hashes. Each container image was then replaced by its pinned reference, as
`testbed/sn_manifests.py` D6 does before the first apply, and the hash recomputed. The "start check only" run
(workflow S2 sessions, x0_only) confirms on fresh runners that the cluster produces these hashes.
