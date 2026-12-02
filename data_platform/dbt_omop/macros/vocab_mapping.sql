{% macro resolve_distinct_code_map(distinct_codes_cte, vocab_table) -%}
SELECT
    dc.source_vocab,
    dc.source_code,
    COALESCE(
        c_std.concept_id,
        CASE
            WHEN c_src.standard_concept = 'S' AND c_src.invalid_reason IS NULL
                THEN c_src.concept_id
            ELSE NULL
        END,
        0
    )::integer AS standard_concept_id,
    COALESCE(
        c_std.domain_id,
        CASE
            WHEN c_src.standard_concept = 'S' AND c_src.invalid_reason IS NULL
                THEN c_src.domain_id
            ELSE NULL
        END
    ) AS target_domain_id,
    COALESCE(MIN(c_src.concept_id) OVER (PARTITION BY dc.source_vocab, dc.source_code), 0)::integer AS source_concept_id
FROM {{ distinct_codes_cte }} AS dc
LEFT JOIN {{ vocab_table }} AS c_src
  ON c_src.vocabulary_id = ANY(string_to_array(dc.source_vocab, '|'))
 AND c_src.concept_code = dc.source_code
LEFT JOIN {{ source('vocab', 'concept_relationship') }} AS cr
  ON cr.concept_id_1 = c_src.concept_id
 AND cr.relationship_id = 'Maps to'
 AND cr.invalid_reason IS NULL
LEFT JOIN {{ vocab_table }} AS c_std
  ON c_std.concept_id = cr.concept_id_2
 AND c_std.standard_concept = 'S'
 AND c_std.invalid_reason IS NULL
{%- endmacro %}
