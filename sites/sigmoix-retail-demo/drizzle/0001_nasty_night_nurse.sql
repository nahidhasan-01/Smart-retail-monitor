CREATE TABLE `analysis_upload_parts` (
	`job_id` text NOT NULL,
	`part_number` integer NOT NULL,
	`etag` text NOT NULL,
	`bytes` integer NOT NULL,
	PRIMARY KEY(`job_id`, `part_number`)
);
--> statement-breakpoint
ALTER TABLE `analysis_jobs` ADD `upload_id` text;