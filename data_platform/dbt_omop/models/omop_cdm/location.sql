{{
    config(
        post_hook=[
            "{{ set_not_null(['location_id']) }}",
            "{{ add_pk('xpk_location', 'location_id', 'omop_cdm') }}",
            "{{ add_index('idx_location_id_1', '(location_id ASC)') }}",
        ]
    )
}}

WITH distinct_locations AS (
    SELECT DISTINCT
        COALESCE("ADDRESS", '') AS addr,
        COALESCE("CITY", '') AS city,
        COALESCE("STATE", '') AS state_raw,
        COALESCE("ZIP", '') AS zip_raw,
        COALESCE("COUNTY", '') AS county_raw,
        AVG("LAT") AS lat,
        AVG("LON") AS lon
    FROM {{ source('synthea_raw', 'patients') }}
    GROUP BY 1, 2, 3, 4, 5
)
SELECT
    ROW_NUMBER() OVER (ORDER BY addr, city, state_raw, zip_raw, county_raw)::integer AS location_id,
    LEFT(NULLIF(addr, ''), 50)::varchar(50) AS address_1,
    NULL::varchar(50) AS address_2,
    LEFT(NULLIF(city, ''), 50)::varchar(50) AS city,
    CASE
        WHEN state_raw = 'Massachusetts' THEN 'MA'
        WHEN state_raw = '' THEN NULL
        ELSE LEFT(state_raw, 2)
    END::varchar(2) AS state,
    LEFT(NULLIF(zip_raw, ''), 9)::varchar(9) AS zip,
    LEFT(NULLIF(county_raw, ''), 20)::varchar(20) AS county,
    LEFT(CONCAT_WS('|', addr, city, state_raw, zip_raw), 50)::varchar(50) AS location_source_value,
    NULL::integer AS country_concept_id,
    'US'::varchar(80) AS country_source_value,
    lat::numeric AS latitude,
    lon::numeric AS longitude
FROM distinct_locations
