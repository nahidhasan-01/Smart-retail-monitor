CREATE TABLE `analysis_jobs` (
	`id` text PRIMARY KEY NOT NULL,
	`owner_id` text NOT NULL,
	`file_name` text NOT NULL,
	`file_size` integer NOT NULL,
	`content_type` text NOT NULL,
	`status` text DEFAULT 'uploading' NOT NULL,
	`stage` text DEFAULT 'uploading' NOT NULL,
	`progress` real DEFAULT 0 NOT NULL,
	`frames_done` integer DEFAULT 0 NOT NULL,
	`frames_total` integer DEFAULT 0 NOT NULL,
	`worker_id` text,
	`lease_token` text,
	`lease_until` integer,
	`result_prefix` text,
	`result_json` text,
	`error_message` text,
	`created_at` integer NOT NULL,
	`updated_at` integer NOT NULL,
	`expires_at` integer NOT NULL
);
--> statement-breakpoint
CREATE INDEX `analysis_owner_created` ON `analysis_jobs` (`owner_id`,`created_at`);--> statement-breakpoint
CREATE INDEX `analysis_queue` ON `analysis_jobs` (`status`,`created_at`);--> statement-breakpoint
CREATE TABLE `analysis_workers` (
	`id` text PRIMARY KEY NOT NULL,
	`last_seen` integer NOT NULL,
	`model_signature` text NOT NULL
);
