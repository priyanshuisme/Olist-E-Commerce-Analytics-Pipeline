-- =============================================================================
-- Olist analysis queries (Spark SQL)
--
-- Tables used (silver + gold Parquet, registered as temp views of the same
-- name by src/sql_runner.py; in Databricks use the equivalent tables):
--   order_details  silver, one row per order ITEM (price is item-level)
--   sellers        silver, one row per seller
--   sales_monthly  gold, one row per purchase month (delivered orders only)
--
-- Conventions used by every query below
--   * Revenue = SUM(price) of delivered orders (freight is excluded).
--   * order_details has one row per item, so anything measured per ORDER
--     (delivery delay, lateness) is de-duplicated to one row per order first,
--     otherwise multi-item orders would count more than once.
--   * delivery_delay_days / is_late are NULL when an order has no delivered
--     date. NULL means "unknown", not "on time", so those rows are excluded
--     from delay and late-rate calculations (never treated as 0 or false).
--   * The order_payment_* columns repeat on every item row of an order, so
--     they are never summed. Money is always summed from price.
--
-- Each statement starts with "-- QUERY <id>: <title>" (the runner uses it to
-- find the query). Statements end with a semicolon. Keep semicolons out of
-- comments. Each statement can be pasted into its own Databricks %sql cell.
-- =============================================================================


-- QUERY 1: Top 3 product categories by revenue within each customer state
-- Business question: In each state, which categories bring in the most
--   revenue? Useful for regional assortment and marketing decisions.
-- Technique: ROW_NUMBER() OVER (PARTITION BY state ORDER BY revenue DESC)
--   ranks categories separately inside each state, then we keep rank <= 3.
--   A plain LIMIT cannot do "top N per group". ROW_NUMBER always returns
--   exactly 3 rows per state (RANK could return more on ties), and the
--   category name is a tie-breaker so results are deterministic.
-- NULL handling: no delivery columns are used. Orders that were not
--   delivered are excluded, so cancelled orders do not count as revenue.
WITH category_revenue AS (
    SELECT customer_state,
           product_category_name_english AS category,
           SUM(price)                    AS revenue
    FROM order_details
    WHERE order_status = 'delivered'
    GROUP BY customer_state, product_category_name_english
),
ranked AS (
    SELECT customer_state,
           category,
           revenue,
           ROW_NUMBER() OVER (
               PARTITION BY customer_state
               ORDER BY revenue DESC, category
           ) AS category_rank
    FROM category_revenue
)
SELECT customer_state, category, revenue, category_rank
FROM ranked
WHERE category_rank <= 3
ORDER BY customer_state, category_rank;


-- QUERY 2: Month-over-month revenue growth %
-- Business question: Is the business growing, and how fast month to month?
-- Technique: LAG() looks at the previous row's value without a self-join.
--   Growth % = (this month - previous month) / previous month * 100.
--   NULLIF avoids division by zero. The first month has no previous month, so
--   its growth is NULL (not 0).
--   The data has a gap (no 2016-11 row), so LAG would compare 2016-12 with
--   2016-10. Growth is only reported when the previous row really is the
--   immediately preceding calendar month. Early 2016 months are tiny
--   (1 to 300 orders) so their percentages are huge and not meaningful.
-- NULL handling: sales_monthly already counts delivered orders only and has
--   no delivery columns.
WITH monthly AS (
    SELECT order_month,
           revenue,
           LAG(order_month) OVER (ORDER BY order_month) AS prev_month,
           LAG(revenue)     OVER (ORDER BY order_month) AS prev_revenue
    FROM sales_monthly
)
SELECT order_month,
       revenue,
       prev_month,
       prev_revenue,
       CASE
           WHEN prev_month IS NOT NULL
            AND months_between(to_date(concat(order_month, '-01')),
                               to_date(concat(prev_month,  '-01'))) = 1
           THEN ROUND(100 * (revenue - prev_revenue) / NULLIF(prev_revenue, 0), 2)
       END AS mom_growth_pct
FROM monthly
ORDER BY order_month;


-- QUERY 3: Running total of monthly revenue and 3-month moving average
-- Business question: What is cumulative revenue to date, and what is the
--   smoothed trend once month-to-month noise is removed?
-- Technique: window frames. SUM() with ROWS BETWEEN UNBOUNDED PRECEDING AND
--   CURRENT ROW accumulates from the first month. AVG() with ROWS BETWEEN 2
--   PRECEDING AND CURRENT ROW averages this month and the two before it. ROWS
--   counts physical rows, which is what we want here. (The frame covers the
--   previous 3 rows, which skips the missing 2016-11, so early 2016 is not
--   a clean calendar window.) The moving average stays NULL until three months
--   are available, so a partial window is never shown as a 3-month average.
-- NULL handling: no delivery columns are used.
SELECT order_month,
       revenue,
       SUM(revenue) OVER (
           ORDER BY order_month
           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
       ) AS running_total,
       CASE
           WHEN COUNT(*) OVER (
                    ORDER BY order_month
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) = 3
           THEN ROUND(AVG(revenue) OVER (
                    ORDER BY order_month
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2)
       END AS moving_avg_3m
FROM sales_monthly
ORDER BY order_month;


-- QUERY 4: Customers whose average delivery delay exceeded the overall average
-- Business question: Which customers had a worse than typical delivery
--   experience? (Candidates for apology vouchers or service follow-up.)
-- Technique: CTEs build the answer in readable steps. order_delays is one row
--   per delivered order, so a 5-item order does not outweigh a 1-item order.
--   per_customer averages that per customer, overall is the benchmark, and the
--   final CROSS JOIN against the one-row benchmark filters customers above it.
--   Delay is days after the estimated date, so negative means early. The
--   overall average is therefore usually below zero.
-- NULL handling: orders without a delivered date have a NULL delay and are
--   excluded up front (IS NOT NULL), so they affect neither a customer's
--   average nor the overall benchmark.
WITH order_delays AS (
    SELECT DISTINCT customer_unique_id, order_id, delivery_delay_days
    FROM order_details
    WHERE order_status = 'delivered'
      AND delivery_delay_days IS NOT NULL
),
overall AS (
    SELECT AVG(delivery_delay_days) AS overall_avg_delay_days
    FROM order_delays
),
per_customer AS (
    SELECT customer_unique_id,
           COUNT(*)                   AS delivered_orders,
           AVG(delivery_delay_days)   AS avg_delay_days
    FROM order_delays
    GROUP BY customer_unique_id
)
SELECT c.customer_unique_id,
       c.delivered_orders,
       ROUND(c.avg_delay_days, 2)                            AS avg_delay_days,
       ROUND(o.overall_avg_delay_days, 2)                    AS overall_avg_delay_days,
       ROUND(c.avg_delay_days - o.overall_avg_delay_days, 2) AS delay_vs_overall_days
FROM per_customer c
CROSS JOIN overall o
WHERE c.avg_delay_days > o.overall_avg_delay_days
ORDER BY delay_vs_overall_days DESC, c.customer_unique_id;


-- QUERY 5: Seller states ranked by late-delivery rate
-- Business question: Which seller regions struggle most to deliver on time?
-- Technique: a CTE reduces order_details to one row per (order, seller) with
--   its lateness flag. A JOIN to the sellers table brings in seller_state,
--   which order_details does not have. RANK() orders the states by late rate.
--   States with fewer than 100 deliveries are dropped (HAVING), because a
--   rate over a handful of orders is noise.
-- NULL handling: is_late is NULL when there is no delivered date. Those rows
--   are excluded (IS NOT NULL), so the rate is late deliveries divided by
--   deliveries with a known outcome.
WITH seller_deliveries AS (
    SELECT DISTINCT order_id, seller_id, is_late
    FROM order_details
    WHERE order_status = 'delivered'
      AND is_late IS NOT NULL
),
state_rates AS (
    SELECT s.seller_state,
           COUNT(*)                                   AS deliveries,
           SUM(CASE WHEN d.is_late THEN 1 ELSE 0 END) AS late_deliveries
    FROM seller_deliveries d
    JOIN sellers s ON d.seller_id = s.seller_id
    GROUP BY s.seller_state
    HAVING COUNT(*) >= 100
)
SELECT RANK() OVER (ORDER BY late_deliveries / deliveries DESC) AS late_rank,
       seller_state,
       deliveries,
       late_deliveries,
       ROUND(100 * late_deliveries / deliveries, 2)             AS late_rate_pct
FROM state_rates
ORDER BY late_rank, seller_state;


-- QUERY 6: Customer repeat purchase analysis
-- Business question: How many customers come back, and how long do they take
--   to place a second order?
-- Technique: window functions over customer_unique_id (a person, unlike
--   customer_id which changes with every order). ROW_NUMBER numbers each
--   customer's orders by time, LEAD fetches the next order's timestamp, and
--   COUNT() OVER gives the customer's total orders. Keeping only order 1
--   yields one row per customer with first order date, order count and days
--   to the second order, with no self-join.
--   Orders are de-duplicated first (order_details has one row per item) and
--   cancelled/unavailable orders are ignored because they were never real
--   purchases.
-- NULL handling: a one-order customer has no second order, so days_to_second_order
--   is NULL (not 0). Delivery delay columns are not used here.
WITH customer_orders AS (
    SELECT DISTINCT customer_unique_id, order_id, order_purchase_timestamp
    FROM order_details
    WHERE order_status NOT IN ('canceled', 'unavailable')
),
sequenced AS (
    SELECT customer_unique_id,
           order_purchase_timestamp,
           ROW_NUMBER() OVER (PARTITION BY customer_unique_id
                              ORDER BY order_purchase_timestamp, order_id) AS order_seq,
           LEAD(order_purchase_timestamp) OVER (PARTITION BY customer_unique_id
                              ORDER BY order_purchase_timestamp, order_id) AS next_order_timestamp,
           COUNT(*) OVER (PARTITION BY customer_unique_id)                 AS number_of_orders
    FROM customer_orders
)
SELECT customer_unique_id,
       CAST(order_purchase_timestamp AS DATE)                    AS first_order_date,
       number_of_orders,
       DATEDIFF(next_order_timestamp, order_purchase_timestamp)  AS days_to_second_order
FROM sequenced
WHERE order_seq = 1
ORDER BY number_of_orders DESC, days_to_second_order ASC NULLS LAST, customer_unique_id;


-- QUERY 7: Revenue contribution by category with cumulative % (Pareto 80/20)
-- Business question: How concentrated is revenue? Do a few categories carry
--   most of it?
-- Technique: each category's share is its revenue divided by the grand total
--   (SUM() OVER () is a window over the whole table, no subquery needed). A
--   running SUM() of the shares, in descending revenue order, gives the
--   cumulative %. A category is class A when the cumulative share BEFORE it
--   is still under 80%, i.e. it is needed to reach the 80% mark.
-- NULL handling: no delivery columns are used. Products with no category
--   appear as 'unknown' (filled in silver), so no revenue is dropped.
WITH category_revenue AS (
    SELECT product_category_name_english AS category,
           SUM(price)                    AS revenue
    FROM order_details
    WHERE order_status = 'delivered'
    GROUP BY product_category_name_english
),
shares AS (
    SELECT category,
           revenue,
           CAST(revenue AS DOUBLE) / SUM(CAST(revenue AS DOUBLE)) OVER () AS revenue_share
    FROM category_revenue
),
cumulative AS (
    SELECT category,
           revenue,
           revenue_share,
           SUM(revenue_share) OVER (
               ORDER BY revenue DESC, category
               ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
           ) AS cumulative_share
    FROM shares
)
SELECT ROW_NUMBER() OVER (ORDER BY revenue DESC, category) AS revenue_rank,
       category,
       revenue,
       ROUND(100 * revenue_share, 2)     AS revenue_pct,
       ROUND(100 * cumulative_share, 2)  AS cumulative_pct,
       CASE WHEN cumulative_share - revenue_share < 0.8
            THEN 'A (top 80%)' ELSE 'B (last 20%)' END AS pareto_class
FROM cumulative
ORDER BY revenue_rank;


-- QUERY 8a: UNOPTIMIZED - share of each state's revenue that arrived late
-- Business question: For each customer state, how much of its delivered
--   revenue came from orders that were delivered after the promised date?
--   (Queries 8a and 8b return identical results.)
-- Why this version is slow:
--   * three correlated scalar subqueries, each re-reading order_details, on
--     top of the driver query. The outer WHERE delivered_orders > 0 also makes
--     Spark evaluate that subquery a second time. Result: 5 scans of
--     order_details, 14 aggregations, 8 shuffles and 4 joins in the plan
--   * the driver is SELECT DISTINCT over SELECT * of the whole wide table
--   * the filters live inside each subquery instead of being applied once
--   * COUNT(DISTINCT) in a subquery, and a final WHERE to drop states with no
--     matching rows, which the other version never produces
-- NULL handling: only delivered orders with a known is_late are counted, in
--   every subquery, so the numerator and denominator cover the same orders.
SELECT customer_state,
       delivered_orders,
       delivered_revenue,
       late_revenue,
       ROUND(100 * late_revenue / delivered_revenue, 2) AS late_revenue_pct
FROM (
    SELECT s.customer_state,
           (SELECT COUNT(DISTINCT x.order_id)
            FROM order_details x
            WHERE x.customer_state = s.customer_state
              AND x.order_status = 'delivered'
              AND x.is_late IS NOT NULL)                AS delivered_orders,
           (SELECT SUM(x.price)
            FROM order_details x
            WHERE x.customer_state = s.customer_state
              AND x.order_status = 'delivered'
              AND x.is_late IS NOT NULL)                AS delivered_revenue,
           (SELECT COALESCE(SUM(x.price), 0)
            FROM order_details x
            WHERE x.customer_state = s.customer_state
              AND x.order_status = 'delivered'
              AND x.is_late)                            AS late_revenue
    FROM (SELECT DISTINCT customer_state
          FROM (SELECT * FROM order_details) t) s
) r
WHERE delivered_orders > 0
ORDER BY late_revenue_pct DESC, customer_state;


-- QUERY 8b: OPTIMIZED - same question as 8a
-- What changed and why it is faster:
--   1. One scan instead of five. The three correlated subqueries become one
--      GROUP BY with conditional aggregation (CASE WHEN is_late), so every
--      number is computed in a single pass over the data. The plan shrinks to
--      1 scan, 4 aggregations, 3 shuffles and no joins.
--   2. Filter early. The WHERE clause runs once, before the aggregation, so
--      only delivered orders with a known outcome are ever grouped.
--   3. Read only the needed columns. No SELECT *. Only customer_state,
--      order_id, price, order_status and is_late are read. In Parquet that
--      means 5 of 27 columns come off disk (the wide table has 27).
--   4. No per-state re-execution and no DISTINCT driver query. GROUP BY already
--      yields one row per state.
--   Note: Catalyst already prunes unused columns and pushes filters down (8a
--   reads only 1 to 4 columns per scan too), so point 3 helps little in Spark.
--   The big win is points 1 and 4: Spark does not merge several correlated
--   subqueries into one scan for you. Run "python run_sql.py --query 8" to
--   see scan counts and timings (a typical speedup on this small data is about
--   2x and varies from run to run, the plan difference is the stable part).
-- NULL handling: identical to 8a. is_late IS NOT NULL keeps unknown outcomes out
--   of both the numerator and the denominator.
SELECT customer_state,
       COUNT(DISTINCT order_id)                                      AS delivered_orders,
       SUM(price)                                                    AS delivered_revenue,
       COALESCE(SUM(CASE WHEN is_late THEN price END), 0)            AS late_revenue,
       ROUND(100 * COALESCE(SUM(CASE WHEN is_late THEN price END), 0)
                 / SUM(price), 2)                                    AS late_revenue_pct
FROM order_details
WHERE order_status = 'delivered'
  AND is_late IS NOT NULL
GROUP BY customer_state
ORDER BY late_revenue_pct DESC, customer_state;
