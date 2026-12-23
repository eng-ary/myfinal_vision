# Data card: What Changed? dataset, version 1

**Summary.** 60 pairs of real photos (before and after) taken by the team. 59 are used. Pair A40 failed the alignment check: 39 of its 40 matches agreed, but all in one small part of the photo.

| Split | Added | Removed | No Change | Total |
|---|---:|---:|---:|---:|
| Train | 17 | 20 | 4 | 41 |
| Validation | 4 | 4 | 1 | 9 |
| Test | 4 | 5 | 0 | 9 |
| Total | 25 | 29 | 5 | 59 |

These are pairs, not object counts.

**Task.** Predict Background, Added or Removed for every pixel, in the frame of the before photo.

**Collection.** Staged and natural changes, photographed by the two team members. Camera model, date and location were not recorded for every pair.

**Labeling.** A person drew a box around each changed object, SAM (ViT B) made the mask, and the person fixed or redid it. Added objects are drawn on the after photo and Removed objects on the before photo. Lighting changes, shadows, reflections, people and very small regions are not labeled. The mask is black and white and the class comes from the pair label. We did not measure the agreement between two annotators.

**Preprocessing.** The after photo is warped into the before frame with a RANSAC homography. 27 pairs reused a homography from earlier runs (mostly SIFT) and 32 used ORB. Images are resized to 256 x 256. Masks use nearest neighbor.

**Pixel balance (training).** Background 2,549,047, Added 48,692, Removed 89,237. About 5% of the pixels are changed.

**Splits.** Random by pair with seed 42. The first cut is balanced by class. Every pair is in one split only.

**Frozen test set.** `frozen_test_set.csv`, 9 pairs: A11, A12, A17, A26, A36, A43, A45, A53, A59.
SHA 256: `c90b89cf34ddb8801b04e5f54ecc5c35c59af038d3406ddb6b077c0ec1b8e430`

**Known gaps.**
* Very small. The test set is 18 photos and has no No Change pair.
* The test pairs were evaluated more than once during the project.
* Locations were not recorded, so the same place may appear in two splits.
* No night photos, no crowded scenes, no large viewpoint changes.
* Each pair has only one kind of change.

**Privacy and rights.** Photos were taken in our own or permitted spaces. People are not a target class. Faces, plates and other identifying details must be avoided or hidden before any release. We have not confirmed redistribution rights for every photo, so the photos are not public.

**Intended use.** Course work on change detection. Not for surveillance, legal evidence or safety decisions.
