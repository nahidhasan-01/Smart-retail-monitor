import { sqliteTable, text, integer, real, index, primaryKey } from 'drizzle-orm/sqlite-core';

export const analysisJobs = sqliteTable('analysis_jobs', {
  id: text('id').primaryKey(),
  ownerId: text('owner_id').notNull(),
  fileName: text('file_name').notNull(),
  fileSize: integer('file_size').notNull(),
  contentType: text('content_type').notNull(),
  status: text('status').notNull().default('uploading'),
  stage: text('stage').notNull().default('uploading'),
  progress: real('progress').notNull().default(0),
  framesDone: integer('frames_done').notNull().default(0),
  framesTotal: integer('frames_total').notNull().default(0),
  workerId: text('worker_id'),
  leaseToken: text('lease_token'),
  leaseUntil: integer('lease_until'),
  uploadId: text('upload_id'),
  resultPrefix: text('result_prefix'),
  resultJson: text('result_json'),
  errorMessage: text('error_message'),
  createdAt: integer('created_at').notNull(),
  updatedAt: integer('updated_at').notNull(),
  expiresAt: integer('expires_at').notNull(),
}, table => [index('analysis_owner_created').on(table.ownerId, table.createdAt), index('analysis_queue').on(table.status, table.createdAt)]);

export const analysisWorkers = sqliteTable('analysis_workers', {
  id: text('id').primaryKey(),
  lastSeen: integer('last_seen').notNull(),
  modelSignature: text('model_signature').notNull(),
});

export const analysisUploadParts = sqliteTable('analysis_upload_parts', {
  jobId: text('job_id').notNull(),
  partNumber: integer('part_number').notNull(),
  etag: text('etag').notNull(),
  bytes: integer('bytes').notNull(),
}, table => [primaryKey({ columns: [table.jobId, table.partNumber] })]);

export const analysisEventReviews = sqliteTable('analysis_event_reviews', {
  id: text('id').primaryKey(),
  jobId: text('job_id').notNull(),
  ownerId: text('owner_id').notNull(),
  eventId: text('event_id'),
  startSeconds: real('start_seconds').notNull(),
  endSeconds: real('end_seconds').notNull(),
  verdict: text('verdict').notNull(),
  reviewerName: text('reviewer_name').notNull(),
  notes: text('notes').notNull(),
  createdAt: integer('created_at').notNull(),
  updatedAt: integer('updated_at').notNull(),
}, table => [index('analysis_reviews_job').on(table.jobId,table.ownerId)]);
