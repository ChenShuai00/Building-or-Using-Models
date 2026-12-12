# Compute provisioning guidelines

Assess the target sentence and the immediately preceding and following sentences together. At a section boundary, use the context present in that section. Ignore the paper's venue, affiliations, and presumed equipment. Retrieval matches identify passages for review. Each decision requires evidence about this study.

## Decide whether a resource was used

Include training, inference, evaluation, baseline runs, ablations, data generation, efficiency measurements and supplementary experiments performed in this study. Count reported experiments in tables, captions, appendices and statements that connect credits or allocations to the work. Exclude related work, reproduced results from other studies, future recommendations, generic acknowledgements, equipment specifications, pricing, negated use and capability claims in isolation. Record unresolved evidence for separate review.

## Assign each resource to one provisioning mode

An explicit source takes precedence over a device name. Record all applicable modes when multiple resources are involved.

| Code | Manuscript term | Decision rule |
| --- | --- | --- |
| L1_INTERNAL | Local physical hardware | Count internal servers, workstations, private clusters and specific CPUs or GPUs with demonstrated use and no external source stated. Usage of donated hardware requires a link to the study. |
| L2_CLOUD | Commercial cloud | Count commercial compute instances, platform access and cloud credits linked to this work. Assign TPUs to this category by default when the source is unspecified. |
| L3_PUBLIC_HPC | Shared HPC | Count access to shared public, national, regional or university supercomputing facilities, including named facilities, time allocations and allocated node hours. |
| L4_EXTERNAL_API | Hosted model APIs | Count calls to externally operated models, endpoints and hosted inference services, including managed model services. Require separate infrastructure evidence for a cloud label. |

For a downloaded model, classify the hardware on which it ran. Remote access to a managed model and local execution of its weights have different provisioning implications. Treat generic references to runtime, memory or complexity without specific author-side use as insufficient evidence. Count a resource once even when both its platform and hardware are mentioned.

## Record the auxiliary classifier target

The training implementation also predicts L5_OPEN_MODEL. Assign this target for author-side reuse of an existing pretrained or openly available model artifact, including initialization, fine-tuning, frozen inference and backbone reuse. Names of methods or architectures alone are insufficient. This auxiliary output does not enter the four provisioning indicators or the eight configurations. L0_NO_SPECIFIC_RESOURCE is the derived complement of the five training targets. Determine paper-level compute identifiability from L1 through L4 alone.

## Independent review and partitioning

Reviewers work independently before discussing differences in evidence of use and resource origin. Retain the latest confirmed coding for repeated passages. Keep every passage from a paper in one split and exclude all validation and test papers from teacher sampling. Preserve uncertain observations separately until resolved. A zero in a released indicator means that qualifying evidence was not identified.
