# Data dictionary (synthetic)

| Table | 1 row = | Key |
|---|---|---|
| customers | 1 customer | customer_id |
| policies | 1 year of cover for 1 vehicle | policy_no (renewal points back with previous_policy_no) |
| claims | 1 claim | claim_id, policy_no, garage_id |
| investigations | 1 investigated claim, written when it closes | claim_id |
| payments | 1 premium installment | policy_no + installment_no |
| interactions | 1 call / email / branch visit | customer_id, policy_no |
| agents | 1 agent | agent_id |
| garages | 1 garage | garage_id |

## Claim life cycle
1. Accident (`accident_date`)
2. Customer reports it (`reported_date`). **The fraud score is needed here.**
3. Some claims are investigated; the result comes 2 to 11 weeks later (`investigations`)
4. Claim is closed: `claim_status`, `approved_amount`, `rejection_reason`, `settlement_date`

## Less obvious columns
| Column | Meaning |
|---|---|
| idv / sum_insured | Insured value of the vehicle |
| ncb_percent | No-claim bonus, grows each year without a claim |
| voluntary_deductible | Part of a claim the customer pays |
| fir_filed | Police report filed |
| is_network_garage | Garage has a cashless tie-up with the insurer |
