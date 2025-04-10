"use client"

import { useState } from "react"
import { Card, CardContent } from "@/components/ui/card"
import { Label } from "@/components/ui/label"
import { Slider } from "@/components/ui/slider"
import { Switch } from "@/components/ui/switch"

export function DecisionTreeConfig() {
  const [maxDepth, setMaxDepth] = useState(5)
  const [minSamplesSplit, setMinSamplesSplit] = useState(2)
  const [usePruning, setUsePruning] = useState(true)

  return (
    <Card className="border-none shadow-none">
      <CardContent className="space-y-6 pt-6">
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <Label htmlFor="max-depth">Max Depth: {maxDepth}</Label>
          </div>
          <Slider
            id="max-depth"
            min={1}
            max={20}
            step={1}
            value={[maxDepth]}
            onValueChange={(value) => setMaxDepth(value[0])}
          />
          <p className="text-xs text-muted-foreground">
            Maximum depth of the tree. Controls complexity and potential overfitting.
          </p>
        </div>

        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <Label htmlFor="min-samples-split">Min Samples Split: {minSamplesSplit}</Label>
          </div>
          <Slider
            id="min-samples-split"
            min={2}
            max={20}
            step={1}
            value={[minSamplesSplit]}
            onValueChange={(value) => setMinSamplesSplit(value[0])}
          />
          <p className="text-xs text-muted-foreground">Minimum number of samples required to split an internal node.</p>
        </div>

        <div className="flex items-center space-x-2">
          <Switch id="pruning" checked={usePruning} onCheckedChange={setUsePruning} />
          <Label htmlFor="pruning">Use pruning</Label>
        </div>

        <div className="rounded-md bg-muted p-4">
          <h4 className="mb-2 text-sm font-medium">About Decision Trees</h4>
          <p className="text-sm text-muted-foreground">
            Decision trees create a model that predicts the value of a target variable by learning simple decision rules
            inferred from the data features. They are easy to interpret and can handle both numerical and categorical
            data.
          </p>
        </div>
      </CardContent>
    </Card>
  )
}
