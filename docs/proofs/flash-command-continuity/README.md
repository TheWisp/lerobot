# FLASH command continuity validation

Validated on 2026-12-13 against `main` at `203db89d0c0a3ded8304a39aac21acb200e506e0`.
No physical robot movement was performed during this extraction.

The execution and bounded-queue suites pass with the extracted change. Each
regression was also checked with the corresponding old behavior restored in
isolation, then the production fix restored:

| Scenario                                                      | Restored defect                                      | Result                                                                                                                |
| ------------------------------------------------------------- | ---------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| Camera update during approach, while feedback trails commands | Replan starts at measured joint feedback             | `test_camera_replan_does_not_reverse_approach_when_joint_feedback_lags` fails: replacement moves away from its target |
| Object blocks jaws before the commanded close position        | Next stage starts the gripper from measured feedback | `test_stage_entry_and_camera_replan_preserve_commanded_grip` fails for both hold and release cases                    |
| Approach reaches the first demonstrated tool pose             | Solve that same pose again for the first demo sample | `test_entry_endpoint_and_first_demo_sample_share_the_same_joint_solution` fails: adjacent joint commands differ       |

The endpoint refinement remains present; it runs before the approach so both
sides of the boundary share the refined solution. Existing total IK solve and
motor command checks remain in the bounded-queue suite.

These checks establish command continuity. They do not establish physical grasp
accuracy, collision clearance, or a dynamically constrained trajectory.
