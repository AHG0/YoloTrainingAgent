-- YoloTrainingAgent MySQL 8 schema.
-- Current state is normalized for querying; flexible model/tool payloads use JSON.
-- Every mutation must append domain_events and outbox_events in the same transaction.

CREATE DATABASE IF NOT EXISTS yolo_training_agent
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_0900_ai_ci;
USE yolo_training_agent;

CREATE TABLE dataset_versions (
  dataset_id VARCHAR(128) PRIMARY KEY,
  task VARCHAR(64) NOT NULL,
  source_type VARCHAR(32) NOT NULL,
  purpose VARCHAR(32) NOT NULL,
  parent_dataset_id VARCHAR(128) NULL,
  source_uri TEXT NULL,
  data_yaml_path TEXT NULL,
  sample_count INT UNSIGNED NOT NULL DEFAULT 0,
  manifest_hash VARCHAR(128) NOT NULL DEFAULT '',
  classes JSON NOT NULL,
  split_config JSON NOT NULL,
  is_holdout_locked BOOLEAN NOT NULL DEFAULT FALSE,
  notes TEXT NOT NULL,
  version INT UNSIGNED NOT NULL DEFAULT 1,
  created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  updated_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6) ON UPDATE CURRENT_TIMESTAMP(6),
  deleted_at DATETIME(6) NULL,
  CONSTRAINT fk_dataset_parent FOREIGN KEY (parent_dataset_id)
    REFERENCES dataset_versions(dataset_id) ON DELETE RESTRICT ON UPDATE CASCADE,
  INDEX ix_dataset_task_purpose (task, purpose, deleted_at),
  INDEX ix_dataset_parent (parent_dataset_id),
  INDEX ix_dataset_created (created_at)
) ENGINE=InnoDB;

CREATE TABLE training_agent_runs (
  run_id VARCHAR(128) PRIMARY KEY,
  campaign_id VARCHAR(128) NOT NULL,
  task VARCHAR(64) NOT NULL,
  mode VARCHAR(16) NOT NULL,
  status VARCHAR(32) NOT NULL,
  objective TEXT NOT NULL,
  dataset_id VARCHAR(128) NULL,
  holdout_dataset_id VARCHAR(128) NULL,
  job_id VARCHAR(128) NULL,
  experiment_id VARCHAR(128) NULL,
  request_payload JSON NOT NULL,
  plan_payload JSON NULL,
  analysis_payload JSON NULL,
  planner VARCHAR(64) NULL,
  planner_model VARCHAR(128) NULL,
  error_message TEXT NULL,
  version INT UNSIGNED NOT NULL DEFAULT 1,
  created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  updated_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6) ON UPDATE CURRENT_TIMESTAMP(6),
  deleted_at DATETIME(6) NULL,
  CONSTRAINT fk_run_dataset FOREIGN KEY (dataset_id)
    REFERENCES dataset_versions(dataset_id) ON DELETE RESTRICT ON UPDATE CASCADE,
  CONSTRAINT fk_run_holdout FOREIGN KEY (holdout_dataset_id)
    REFERENCES dataset_versions(dataset_id) ON DELETE RESTRICT ON UPDATE CASCADE,
  INDEX ix_run_status_updated (status, updated_at),
  INDEX ix_run_task_created (task, created_at),
  INDEX ix_run_campaign (campaign_id, created_at),
  INDEX ix_run_job (job_id),
  INDEX ix_run_experiment (experiment_id)
) ENGINE=InnoDB;

CREATE TABLE training_jobs (
  job_id VARCHAR(128) PRIMARY KEY,
  run_id VARCHAR(128) NULL,
  dataset_id VARCHAR(128) NOT NULL,
  task VARCHAR(64) NOT NULL,
  model_name VARCHAR(128) NOT NULL,
  status VARCHAR(32) NOT NULL,
  celery_task_id VARCHAR(255) NULL,
  execution_backend VARCHAR(32) NULL,
  idempotency_key VARCHAR(191) NOT NULL,
  hyper_params JSON NOT NULL,
  progress JSON NOT NULL,
  result_metrics JSON NOT NULL,
  started_at DATETIME(6) NULL,
  finished_at DATETIME(6) NULL,
  elapsed_ms BIGINT UNSIGNED NOT NULL DEFAULT 0,
  log_path TEXT NULL,
  weights_path TEXT NULL,
  artifact_uri TEXT NULL,
  metrics_path TEXT NULL,
  error_code VARCHAR(128) NULL,
  error_message TEXT NULL,
  promoted_version_id VARCHAR(128) NULL,
  notes TEXT NOT NULL,
  version INT UNSIGNED NOT NULL DEFAULT 1,
  created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  updated_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6) ON UPDATE CURRENT_TIMESTAMP(6),
  deleted_at DATETIME(6) NULL,
  CONSTRAINT uq_job_idempotency UNIQUE (idempotency_key),
  CONSTRAINT uq_job_celery_task UNIQUE (celery_task_id),
  CONSTRAINT fk_job_run FOREIGN KEY (run_id)
    REFERENCES training_agent_runs(run_id) ON DELETE RESTRICT ON UPDATE CASCADE,
  CONSTRAINT fk_job_dataset FOREIGN KEY (dataset_id)
    REFERENCES dataset_versions(dataset_id) ON DELETE RESTRICT ON UPDATE CASCADE,
  INDEX ix_job_status_updated (status, updated_at),
  INDEX ix_job_task_created (task, created_at),
  INDEX ix_job_run (run_id),
  INDEX ix_job_dataset (dataset_id)
) ENGINE=InnoDB;

CREATE TABLE experiments (
  experiment_id VARCHAR(128) PRIMARY KEY,
  run_id VARCHAR(128) NOT NULL,
  campaign_id VARCHAR(128) NOT NULL,
  job_id VARCHAR(128) NULL,
  task VARCHAR(64) NOT NULL,
  dataset_id VARCHAR(128) NOT NULL,
  dataset_lineage_root VARCHAR(128) NOT NULL,
  holdout_dataset_id VARCHAR(128) NOT NULL,
  round_index INT UNSIGNED NOT NULL,
  baseline_experiment_id VARCHAR(128) NULL,
  status VARCHAR(32) NOT NULL,
  decision VARCHAR(32) NOT NULL,
  hypothesis TEXT NOT NULL,
  changed_fields JSON NOT NULL,
  hyper_params JSON NOT NULL,
  budget JSON NOT NULL,
  metrics JSON NOT NULL,
  metric_deltas JSON NOT NULL,
  improved BOOLEAN NULL,
  stop_reason TEXT NULL,
  evidence JSON NOT NULL,
  version INT UNSIGNED NOT NULL DEFAULT 1,
  created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  updated_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6) ON UPDATE CURRENT_TIMESTAMP(6),
  deleted_at DATETIME(6) NULL,
  CONSTRAINT uq_experiment_campaign_round UNIQUE (campaign_id, round_index),
  CONSTRAINT fk_experiment_run FOREIGN KEY (run_id)
    REFERENCES training_agent_runs(run_id) ON DELETE RESTRICT ON UPDATE CASCADE,
  CONSTRAINT fk_experiment_job FOREIGN KEY (job_id)
    REFERENCES training_jobs(job_id) ON DELETE RESTRICT ON UPDATE CASCADE,
  CONSTRAINT fk_experiment_dataset FOREIGN KEY (dataset_id)
    REFERENCES dataset_versions(dataset_id) ON DELETE RESTRICT ON UPDATE CASCADE,
  CONSTRAINT fk_experiment_lineage FOREIGN KEY (dataset_lineage_root)
    REFERENCES dataset_versions(dataset_id) ON DELETE RESTRICT ON UPDATE CASCADE,
  CONSTRAINT fk_experiment_holdout FOREIGN KEY (holdout_dataset_id)
    REFERENCES dataset_versions(dataset_id) ON DELETE RESTRICT ON UPDATE CASCADE,
  CONSTRAINT fk_experiment_baseline FOREIGN KEY (baseline_experiment_id)
    REFERENCES experiments(experiment_id) ON DELETE RESTRICT ON UPDATE CASCADE,
  INDEX ix_experiment_task_lineage (task, dataset_lineage_root, created_at),
  INDEX ix_experiment_campaign (campaign_id, round_index),
  INDEX ix_experiment_status (status, updated_at),
  INDEX ix_experiment_job (job_id)
) ENGINE=InnoDB;

ALTER TABLE training_agent_runs
  ADD CONSTRAINT fk_run_job FOREIGN KEY (job_id)
    REFERENCES training_jobs(job_id) ON DELETE RESTRICT ON UPDATE CASCADE,
  ADD CONSTRAINT fk_run_experiment FOREIGN KEY (experiment_id)
    REFERENCES experiments(experiment_id) ON DELETE RESTRICT ON UPDATE CASCADE;

CREATE TABLE tool_calls (
  tool_call_pk BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
  run_id VARCHAR(128) NOT NULL,
  call_id VARCHAR(191) NOT NULL,
  sequence_no INT UNSIGNED NOT NULL,
  node_key VARCHAR(128) NULL,
  tool_name VARCHAR(128) NOT NULL,
  outcome VARCHAR(32) NOT NULL,
  arguments_json JSON NOT NULL,
  result_json JSON NULL,
  summary TEXT NOT NULL,
  error_code VARCHAR(128) NULL,
  error_message TEXT NULL,
  started_at DATETIME(6) NULL,
  finished_at DATETIME(6) NULL,
  duration_ms BIGINT UNSIGNED NULL,
  created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  CONSTRAINT uq_tool_call_id UNIQUE (run_id, call_id),
  CONSTRAINT uq_tool_sequence UNIQUE (run_id, sequence_no),
  CONSTRAINT fk_tool_run FOREIGN KEY (run_id)
    REFERENCES training_agent_runs(run_id) ON DELETE RESTRICT ON UPDATE CASCADE,
  INDEX ix_tool_name_outcome (tool_name, outcome, created_at),
  INDEX ix_tool_run_sequence (run_id, sequence_no)
) ENGINE=InnoDB;

CREATE TABLE training_metrics (
  metric_id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
  job_id VARCHAR(128) NOT NULL,
  experiment_id VARCHAR(128) NULL,
  metric_source VARCHAR(32) NOT NULL,
  epoch INT UNSIGNED NOT NULL DEFAULT 0,
  step_no INT UNSIGNED NOT NULL DEFAULT 0,
  metric_name VARCHAR(128) NOT NULL,
  metric_value DOUBLE NOT NULL,
  recorded_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  CONSTRAINT uq_training_metric UNIQUE
    (job_id, metric_source, epoch, step_no, metric_name),
  CONSTRAINT fk_metric_job FOREIGN KEY (job_id)
    REFERENCES training_jobs(job_id) ON DELETE RESTRICT ON UPDATE CASCADE,
  CONSTRAINT fk_metric_experiment FOREIGN KEY (experiment_id)
    REFERENCES experiments(experiment_id) ON DELETE RESTRICT ON UPDATE CASCADE,
  INDEX ix_metric_job_epoch (job_id, epoch, recorded_at),
  INDEX ix_metric_experiment_source (experiment_id, metric_source, metric_name)
) ENGINE=InnoDB;

CREATE TABLE model_artifacts (
  artifact_id VARCHAR(128) PRIMARY KEY,
  job_id VARCHAR(128) NOT NULL,
  experiment_id VARCHAR(128) NULL,
  artifact_type VARCHAR(32) NOT NULL,
  uri TEXT NOT NULL,
  content_hash VARCHAR(128) NULL,
  size_bytes BIGINT UNSIGNED NULL,
  metadata_json JSON NOT NULL,
  is_primary BOOLEAN NOT NULL DEFAULT FALSE,
  created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  deleted_at DATETIME(6) NULL,
  CONSTRAINT fk_artifact_job FOREIGN KEY (job_id)
    REFERENCES training_jobs(job_id) ON DELETE RESTRICT ON UPDATE CASCADE,
  CONSTRAINT fk_artifact_experiment FOREIGN KEY (experiment_id)
    REFERENCES experiments(experiment_id) ON DELETE RESTRICT ON UPDATE CASCADE,
  INDEX ix_artifact_job_type (job_id, artifact_type),
  INDEX ix_artifact_experiment (experiment_id)
) ENGINE=InnoDB;

CREATE TABLE domain_events (
  event_id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
  event_uuid CHAR(36) NOT NULL,
  aggregate_type VARCHAR(64) NOT NULL,
  aggregate_id VARCHAR(128) NOT NULL,
  aggregate_version INT UNSIGNED NOT NULL,
  event_type VARCHAR(128) NOT NULL,
  actor_type VARCHAR(32) NOT NULL,
  actor_id VARCHAR(128) NULL,
  correlation_id VARCHAR(128) NULL,
  causation_id VARCHAR(128) NULL,
  idempotency_key VARCHAR(191) NOT NULL,
  payload JSON NOT NULL,
  occurred_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  CONSTRAINT uq_domain_event_uuid UNIQUE (event_uuid),
  CONSTRAINT uq_domain_event_idempotency UNIQUE (idempotency_key),
  CONSTRAINT uq_aggregate_version UNIQUE (aggregate_type, aggregate_id, aggregate_version),
  INDEX ix_event_aggregate (aggregate_type, aggregate_id, occurred_at),
  INDEX ix_event_correlation (correlation_id, occurred_at),
  INDEX ix_event_type_time (event_type, occurred_at)
) ENGINE=InnoDB;

CREATE TABLE outbox_events (
  outbox_id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
  event_id BIGINT UNSIGNED NOT NULL,
  topic VARCHAR(128) NOT NULL,
  partition_key VARCHAR(128) NOT NULL,
  payload JSON NOT NULL,
  status VARCHAR(16) NOT NULL DEFAULT 'pending',
  attempts INT UNSIGNED NOT NULL DEFAULT 0,
  available_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  published_at DATETIME(6) NULL,
  last_error TEXT NULL,
  created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  CONSTRAINT uq_outbox_event UNIQUE (event_id),
  CONSTRAINT fk_outbox_domain_event FOREIGN KEY (event_id)
    REFERENCES domain_events(event_id) ON DELETE RESTRICT ON UPDATE CASCADE,
  INDEX ix_outbox_dispatch (status, available_at, outbox_id)
) ENGINE=InnoDB;

CREATE OR REPLACE VIEW v_dashboard_job_status AS
SELECT task, status, COUNT(*) AS task_count
FROM training_jobs
WHERE deleted_at IS NULL
GROUP BY task, status;

CREATE OR REPLACE VIEW v_dashboard_tool_reliability AS
SELECT
  tool_name,
  COUNT(*) AS total_calls,
  SUM(outcome = 'succeeded') AS succeeded_calls,
  SUM(outcome = 'failed') AS failed_calls,
  SUM(outcome = 'skipped') AS skipped_calls,
  ROUND(
    SUM(outcome = 'succeeded') / NULLIF(SUM(outcome IN ('succeeded', 'failed')), 0),
    4
  ) AS reliability_rate
FROM tool_calls
GROUP BY tool_name;

CREATE OR REPLACE VIEW v_dashboard_agent_success AS
SELECT
  COUNT(*) AS terminal_execute_runs,
  SUM(r.status = 'completed' AND j.status = 'succeeded') AS verified_successful_runs,
  ROUND(
    SUM(r.status = 'completed' AND j.status = 'succeeded') / NULLIF(COUNT(*), 0),
    4
  ) AS verified_training_success_rate
FROM training_agent_runs r
LEFT JOIN training_jobs j ON j.job_id = r.job_id AND j.deleted_at IS NULL
WHERE r.deleted_at IS NULL
  AND r.mode = 'execute'
  AND r.status IN ('completed', 'failed');

-- Operational facts and audit events are append-only or soft-deleted. These
-- guards ensure an accidental DELETE cannot silently change dashboard truth.
DELIMITER $$
CREATE TRIGGER guard_delete_dataset_versions BEFORE DELETE ON dataset_versions
FOR EACH ROW BEGIN SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'hard delete forbidden; set deleted_at and append domain event'; END$$
CREATE TRIGGER guard_delete_training_agent_runs BEFORE DELETE ON training_agent_runs
FOR EACH ROW BEGIN SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'hard delete forbidden; set deleted_at and append domain event'; END$$
CREATE TRIGGER guard_delete_training_jobs BEFORE DELETE ON training_jobs
FOR EACH ROW BEGIN SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'hard delete forbidden; set deleted_at and append domain event'; END$$
CREATE TRIGGER guard_delete_experiments BEFORE DELETE ON experiments
FOR EACH ROW BEGIN SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'hard delete forbidden; set deleted_at and append domain event'; END$$
CREATE TRIGGER guard_delete_tool_calls BEFORE DELETE ON tool_calls
FOR EACH ROW BEGIN SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'tool calls are immutable'; END$$
CREATE TRIGGER guard_delete_training_metrics BEFORE DELETE ON training_metrics
FOR EACH ROW BEGIN SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'training metrics are immutable'; END$$
CREATE TRIGGER guard_delete_model_artifacts BEFORE DELETE ON model_artifacts
FOR EACH ROW BEGIN SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'hard delete forbidden; set deleted_at and append domain event'; END$$
CREATE TRIGGER guard_update_domain_events BEFORE UPDATE ON domain_events
FOR EACH ROW BEGIN SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'domain events are immutable'; END$$
CREATE TRIGGER guard_delete_domain_events BEFORE DELETE ON domain_events
FOR EACH ROW BEGIN SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT = 'domain events are immutable'; END$$
DELIMITER ;
