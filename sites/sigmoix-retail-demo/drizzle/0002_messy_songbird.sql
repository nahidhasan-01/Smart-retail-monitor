CREATE TABLE `analysis_event_reviews` (
	`id` text PRIMARY KEY NOT NULL,
	`job_id` text NOT NULL,
	`owner_id` text NOT NULL,
	`event_id` text,
	`start_seconds` real NOT NULL,
	`end_seconds` real NOT NULL,
	`verdict` text NOT NULL,
	`reviewer_name` text NOT NULL,
	`notes` text NOT NULL,
	`created_at` integer NOT NULL,
	`updated_at` integer NOT NULL
);
--> statement-breakpoint
CREATE INDEX `analysis_reviews_job` ON `analysis_event_reviews` (`job_id`,`owner_id`);