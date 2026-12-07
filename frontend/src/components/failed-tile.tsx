import { TriangleAlertIcon } from "lucide-react"

import type { Job, JobFailure } from "@/lib/api"
import { shortModel } from "@/lib/format"
import { cn } from "@/lib/utils"

/** How many of a job's images were given up on, so progress doesn't keep a placeholder for them. */
export function failedCount(job?: Pick<Job, "result"> | null): number {
  return (job?.result.failed ?? []).reduce((n, f) => n + f.count, 0)
}

/** A grid cell for images that were not made, with the reason. */
export function FailedTile({ failure, className }: { failure: JobFailure; className?: string }) {
  const what = failure.count === 1 ? "1 image failed" : `${failure.count} images failed`
  return (
    <figure
      role="status"
      className={cn("flex aspect-square min-w-0 flex-col gap-1.5 overflow-hidden border border-dashed border-destructive/40 bg-card p-2.5 text-xs", className)}
      title={failure.reason}
    >
      <span className="flex items-center gap-1.5 font-medium text-destructive">
        <TriangleAlertIcon className="size-3.5 shrink-0" />
        {what}
      </span>
      <span className="line-clamp-6 text-muted-foreground">{failure.reason}</span>
      <figcaption className="mt-auto truncate text-[10px] text-muted-foreground">
        {shortModel(failure.model)}
        {failure.concepts.length > 0 && ` · ${failure.concepts.join(", ")}`}
      </figcaption>
    </figure>
  )
}
