{% macro add_pk(constraint_name, column_list, schema_name='omop_cdm') -%}
SET LOCAL maintenance_work_mem = '512MB';
DROP TABLE IF EXISTS "{{ schema_name }}"."{{ this.identifier }}__dbt_backup" CASCADE;
ALTER TABLE {{ this }} DROP CONSTRAINT IF EXISTS {{ constraint_name }};
ALTER TABLE {{ this }} ADD CONSTRAINT {{ constraint_name }} PRIMARY KEY ({{ column_list }});
{%- endmacro %}

{% macro add_index(index_name, expression_sql) -%}
DROP TABLE IF EXISTS "{{ this.schema }}"."{{ this.identifier }}__dbt_backup" CASCADE;
DROP INDEX IF EXISTS "{{ this.schema }}"."{{ index_name }}";
CREATE INDEX {{ index_name }} ON {{ this }} {{ expression_sql }};
{%- endmacro %}

{% macro set_not_null(columns) -%}
{%- for col in columns %}
ALTER TABLE {{ this }} ALTER COLUMN {{ col }} SET NOT NULL;
{%- endfor %}
{%- endmacro %}
