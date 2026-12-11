# Dataset

## Source and licence

| | |
|---|---|
| Name | `customer-support-tickets`, file `aa_dataset-tickets-multi-lang-5-2-50-version.csv` |
| Author | Tobi Bueck, published on Hugging Face |
| Identifier | doi:10.57967/hf/6184 |
| Licence | CC BY-NC 4.0 (attribution, non-commercial) |
| Nature | **Synthetic.** Tickets and labels were generated, not collected from a real service desk. |
| Size | 28,587 tickets (16,338 English, 12,249 German) |
| SHA-256 | `f187c090e59581c2bbf3aa1377c8db4dd647464ecf2ae51bf8966e42e0ed6bc0` |

I searched for a real, openly licensed IT ticket dataset with free-text descriptions and
category and priority labels, and did not find one that could be redistributed. Real
service-desk tickets contain personal and confidential data, so they are rarely published.
The UCI incident event log used in the companion projects has categories and priorities
but no ticket text, so it cannot train a text classifier.

Because the data is synthetic, the results describe how well the method works on this
dataset. They do not predict accuracy on a particular organisation's tickets, which would
require retraining and evaluation on that organisation's labelled history.

The raw file is not committed. `ticketclf download` fetches it and verifies the checksum.
`tests/fixtures/sample_tickets.csv` is a 920-row sample (90 English tickets per queue
plus 20 German tickets), shared under the same licence for the automated tests.

## Columns used

| Column | Use |
|---|---|
| `subject`, `body` | model input (joined as "subject. body"); 2,607 English subjects are empty |
| `queue` | target 1: category, 10 classes |
| `priority` | target 2: low / medium / high |
| `language` | filter: English only |
| `type` | not a model input; used to check performance across ticket types |
| `answer`, `tag_*`, `version` | not used (`answer` is the agent's reply and would leak the label) |

## Class distribution (English)

| Queue | Tickets | Share |
|---|---:|---:|
| Technical Support | 4,737 | 29.0 % |
| Product Support | 3,073 | 18.8 % |
| Customer Service | 2,410 | 14.8 % |
| IT Support | 1,942 | 11.9 % |
| Billing and Payments | 1,595 | 9.8 % |
| Returns and Exchanges | 820 | 5.0 % |
| Service Outages and Maintenance | 664 | 4.1 % |
| Sales and Pre-Sales | 513 | 3.1 % |
| Human Resources | 348 | 2.1 % |
| General Inquiry | 236 | 1.4 % |

Priority: medium 6,618 (40.5 %), high 6,346 (38.8 %), low 3,374 (20.7 %).

The largest queue is 20 times the size of the smallest. Class-weighted training
(`class_weight="balanced"`) was part of the hyperparameter search, and macro F1 (which
weights every class equally) is the selection metric.

## Cleaning and personal data

1. HTML line breaks removed and whitespace normalised.
2. Personal data replaced with typed tokens, at training **and** prediction time:
   e-mail addresses, URLs, IP addresses, card numbers, IBANs, UK National Insurance
   numbers and phone numbers. Placeholders already in the source (`<tel_num>`,
   `<acc_num>`, `[Your Name]`, ...) are mapped to the same tokens (`<PHONE>`,
   `<ACCOUNT>`, `<NAME>`).
   The source was already anonymised by its author: only 1 phone-number-like string
   and no e-mail addresses or URLs were found in the English text.
3. Texts shorter than 10 characters dropped (none in practice).
4. Exact duplicates (after lower-casing and removing punctuation) dropped. If duplicates
   disagreed on a label, every copy would be dropped. 1 exact duplicate was found.

The API and UI never log ticket text, only counts and timings.

## Preventing train/test leakage

The dataset contains **families of paraphrased tickets**: the same scenario written
several times with small wording changes. For example, these two tickets are in the source:

> Problem with Mesh Wi-Fi Network. A financial company encountered connectivity problems
> with the Netgear Nighthawk Mesh Wi-Fi 6 System, which has affected their data analytics...
>
> Problem with Mesh Wi-Fi System. A financial company encountered connectivity problems
> with their Netgear Nighthawk Mesh Wi-Fi 6 System, which has disrupted their data analytics...

With a plain random split, one paraphrase lands in training and the other in testing, and
the test score measures memorisation rather than generalisation. My first split, which only
grouped very close copies (cosine similarity ≥ 0.85), still left 26 % of test tickets with
a training ticket at similarity ≥ 0.7.

The final procedure:

1. TF-IDF (word 1–2-grams) vectors for all tickets.
2. A graph with an edge between two tickets whose cosine similarity is ≥ 0.6; each connected
   component is a group. 3,425 groups contain more than one ticket (8,707 tickets in total),
   and the largest group has 12 tickets.
3. `StratifiedGroupKFold` (stratified by queue, seed 42): one fold of seven becomes the test
   set, then one fold of six of the remainder becomes the validation set.

| Split | Tickets |
|---|---:|
| train | 11,669 |
| validation | 2,334 |
| test | 2,334 |

Audit after the split (TF-IDF fitted on the training set only): the median similarity of a
test ticket to its nearest training ticket is 0.30, the 99th percentile is 0.63, the maximum is
0.68, and **no test ticket has a training neighbour at ≥ 0.7**. The audit is recomputed by
`ticketclf prepare` and saved in `data/processed/data_report.json`.
