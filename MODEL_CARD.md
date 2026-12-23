# Model card: Siamese ResNet 34 for change detection

**Chosen checkpoint.** `siamese_main_seed22.pth`, the lowest validation loss (0.527) of the three seeds.

**Model.** One ResNet 34 with ImageNet weights is applied to both photos. The absolute feature difference at four scales goes to a small decoder with three classes. 21.7 million parameters. Input: two aligned 256 x 256 RGB photos. Output: one class per pixel.

**Training.** 41 of our own pairs. Weighted cross entropy, AdamW (learning rate 1e-4, weight decay 1e-4), batch size 4, random flips, best validation loss kept. PyTorch on a CPU.

**Results of this checkpoint (pooled).**

| | Validation | Test (exploratory) |
|---|---:|---:|
| Added IoU | 0.446 | 0.234 |
| Removed IoU | 0.273 | 0.325 |
| Change mIoU | 0.359 | 0.280 |
| IoU if the class is ignored | 0.645 | 0.534 |
| Right class, among changed pixels found | 71% | 61% |

Three seeds: 0.295 ± 0.116 on validation and 0.192 ± 0.091 on test.

**Fixed version.** A signed difference with swapped training pairs gets a change mIoU of 0.540 and the right class for 99% of the changed pixels it finds, in 5 fold cross validation on all 59 pairs. The original gets 0.243 and 55% in the same test. The signed version misses about twice as many changed pixels. It was tested with one seed and not on a new test set.

**Known failures (original model).**
* **Direction.** The model uses `|before - after|`, so it gives the same answer if the photos are swapped. It can call an added object Removed.
* **Wide masks.** The predicted region is often larger than the object.
* **Small or low contrast objects** can be missed.
* **Large viewpoint changes** break the alignment.

**Intended use.** To point a person to places that may have changed. A person must check the result.

**Do not use for** disputes, legal evidence, surveillance, or any decision about people.

**Ethics.** A wrong "Removed" could lead to a false accusation. No identity recognition or tracking is done.

**Other checkpoints.** We trained the original model twice with seed 42. The two runs had 0.360 and 0.319 on test. Both were saved as `best_siamese_resnet34.pth`, and we did not record which run the file holds now, so we do not use it for the main results.

**Demo model.** The live demo uses `cv_signed/fold3.pth`, the cross validation model with the lowest validation loss. It never saw pairs A7, A10, A14, A21, A30, A34, A38, A43, A45, A50, A52 and A53.
