# Table: public.campaigns (daily rollup)

**Columns**
- `date`: DATE (YYYY-MM-DD)
- `platform`: TEXT (`google`, `meta`, `tiktok`, etc.)
- `account_name`: TEXT
- `campaign_id`: TEXT (unique per platform/account)
- `campaign_name`: TEXT
- `adgroup_name`: TEXT
- `product_sku`: TEXT
- `impressions`: BIGINT
- `clicks`: BIGINT
- `spend`: NUMERIC (USD)
- `conversion`: BIGINT
- `revenue`: NUMERIC (USD)

**Derived metrics (Postgres-safe)**
- `CTR = clicks / NULLIF(impressions, 0)`
- `CPC = spend / NULLIF(clicks, 0)`
- `CPA = spend / NULLIF(conversions, 0)`
- `ROAS = revenue / NULLIF(spend, 0)`

**Query rules**
- Only `SELECT` statements are allowed.
- Prefer aggregates with `GROUP BY` (e.g., by `date`, `campaign_name`, or `platform`) rather than raw row dumps.
- Use explicit date filters like `date BETWEEN 'YYYY-MM-DD' AND 'YYYY-MM-DD'`.
- Add `LIMIT` (e.g., `LIMIT 500`) when returning raw rows.
- Always include units in text answers (USD, %, ratios).
