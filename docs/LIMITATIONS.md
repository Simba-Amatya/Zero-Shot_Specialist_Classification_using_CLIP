# Limitations (stated up front, before any figure is polished)

* Three datasets, three specialties, two models. Nothing here generalises to other specialties or other vision-language models.
* The datasets are curated collections, not screening populations. The prevalence sweep shows *sensitivity to prevalence*; it does not predict real-world performance.
* LC25000 was augmented from a small number of originals, so its images are far from independent. Bootstrap intervals on it are optimistic and are labelled as such. HAM10000 intervals are clustered by lesion (`lesion_id`).
* The CheXpert test set has only 500 studies, so per-finding estimates are noisy and every CheXpert interval is wide.
* Pre-training contamination cannot be ruled out for either model. Differences between conditions on the same images are more trustworthy than absolute levels.
* Prompt S3 is one author's wording among many. The study measures sensitivity to four styles, not to all possible wordings.
* Zero-shot decisions use no tuned threshold (argmax); a different operating point could change H+/H- and is not explored.
* At 1 % prevalence few disease images carry the weight, so intervals are wide.
* No clinician reads the images and no reader study is performed. Every claim is about the model and the benchmark; nothing here supports clinical use.
* Worst-class recall (min(Se, Sp)) is invariant to prevalence by construction (Se and Sp are measured on the unweighted images); only the *accuracy* ranking moves with prevalence. This is the mechanism under test, not a bug.
