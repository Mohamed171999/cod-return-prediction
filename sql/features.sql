-- One row for each order, with only what the store knows at the moment of the order.
-- The history counts earlier orders whose RESULT was already known then. An order that is still on its way,
-- or that comes back next week, must not be used: the store could not know it.
SELECT
    o.order_id,
    o.order_time,
    o.city,
    o.source,
    o.order_value,
    1 - o.address_complete                                  AS address_missing,
    CAST(strftime('%H', o.order_time) AS INTEGER) < 6       AS night,
    strftime('%w', o.order_time) IN ('5', '6')              AS weekend,  -- Friday and Saturday
    COUNT(past.order_id) = 0                                AS no_history,
    COUNT(CASE WHEN past.result = 'Delivered' THEN 1 END)   AS past_delivered,
    COUNT(CASE WHEN past.result = 'Returned'  THEN 1 END)   AS past_returned,
    o.result = 'Returned'                                   AS returned
FROM orders AS o
LEFT JOIN orders AS past
    ON  past.customer_id = o.customer_id
    AND past.result_time < o.order_time
GROUP BY o.order_id
ORDER BY o.order_time, o.order_id;
