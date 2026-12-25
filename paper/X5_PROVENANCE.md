# X5 RetailHero: terms and randomisation

Checked 2026-12-25.

## Terms of use: no licence exists that we could find
| Source | What it says |
|---|---|
| [Competition data page](https://ods.ai/competitions/x5-retailhero-uplift-modeling/data) (now, and archived 2021) | No licence or terms. Free download. |
| ODS.ai service and website agreements | Cover the platform. Nothing specific to this dataset; rules may be set per competition (3.2). |
| Original site `retailhero.ai` | Offline. The Internet Archive has the home page, not the competition rules. |
| [scikit-uplift-data mirror](https://github.com/maks-sh/scikit-uplift-data) | "Each dataset retains its provider's terms." No repository licence. |
| [Hugging Face mirror](https://huggingface.co/datasets/pytorch-lifestream/retailhero-uplift) | No licence field. |

**Practice:** published papers use it openly (Connolly et al., ICML 2023; Rafla et al., IDA 2022), and Connolly et al. released a derived version. That shows custom, not permission.

**What we do:** publish aggregate results and code only; never redistribute the data or customer-level output; point to the source. Ask X5 for written permission (letter below). If a venue needs a licence, move X5 to an appendix or drop it: the shop-sales and simulated results stand without it.

**Permission status (2026-12-25):** the author reports that X5 told their supervisor the use is okay. Reported scope: use in a published academic paper with
aggregate results only. Not yet seen in writing; preferred citation and the assignment method are unconfirmed. Until a written reply is on file, the paper keeps saying that no licence was found.
Once it is, replace that sentence with: "X5 gave written permission to use these data for this paper; we do not redistribute them."

## Randomisation: not documented, but strongly supported
| Evidence | Result |
|---|---|
| Organisers' description | Says only that the flag marks whether there was a communication. |
| Share treated | 49.98% of 200,039 (test of 50%: p = 0.87) |
| Joint balance test, pre-message covariates | p = 0.53 |
| Can a classifier predict treatment from 16 weeks of spending and the client record? | AUC 0.501, p = 0.45 |
| Same test on a planted weak dependence (0.1 log-odds per SD of spending) | AUC 0.525, p < 0.0001, so the test has power |
| Independent test by Rafla et al. (Table 1) | p = 0.7 |
| Published description | Connolly et al.: "marketing trial data" |

These tests cannot rule out assignment that depends on something not in the data. Write "consistent with randomisation", not "randomised by design". Reproduce with `python -m normcausal.x5_randomisation`.

## Letter (draft, not sent)
> **Subject:** Research use of the RetailHero uplift dataset
>
> Hello,
>
> I am preparing an academic paper that uses the RetailHero uplift modelling dataset (2019) published on ODS.ai. I would be grateful for answers to three questions:
>
> 1. May I use the data in a non-commercial academic paper and publish aggregate results? I will not redistribute the data.
> 2. Is there a licence or citation you would like me to use?
> 3. How were customers assigned to receive the SMS? Was it at random, and with what probability?
>
> Thank you,
> [name, affiliation]

Send through the Contact/Support link on ods.ai and to X5 Group's data team.
