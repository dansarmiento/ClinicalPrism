{% macro age_band(age_expr) -%}
CASE
    WHEN {{ age_expr }} < 18 THEN '0-17'
    WHEN {{ age_expr }} BETWEEN 18 AND 34 THEN '18-34'
    WHEN {{ age_expr }} BETWEEN 35 AND 49 THEN '35-49'
    WHEN {{ age_expr }} BETWEEN 50 AND 64 THEN '50-64'
    WHEN {{ age_expr }} BETWEEN 65 AND 74 THEN '65-74'
    ELSE '75+'
END
{%- endmacro %}
