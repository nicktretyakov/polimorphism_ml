"use client"

import { useState } from "react"
import { Card, CardContent } from "@/components/ui/card"
import { Label } from "@/components/ui/label"
import { Slider } from "@/components/ui/slider"
import { Switch } from "@/components/ui/switch"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"

export function RandomForestConfig() {
  const [numTrees, setNumTrees] = useState(100)
  const [maxDepth, setMaxDepth] = useState(5)
  const [minSamplesSplit, setMinSamplesSplit] = useState(2)
  const [bootstrapSamples, setBootstrapSamples] = useState(true)
  const [criterion, setCriterion] = useState("gini")

  return (
    <Card className="border-none shadow-none">
      <CardContent className="space-y-6 pt-6">
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <Label htmlFor="num-trees">Number of Trees: {numTrees}</Label>
          </div>
          <Slider
            id="num-trees"
            min={10}
            max={500}
            step={10}
            value={[numTrees]}
            onValueChange={(value) => setNumTrees(value[0])}
          />
          <p className="text-xs text-muted-foreground">
            The number of trees in the forest. More trees generally improve performance but increase training time.
          </p>
        </div>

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
            Maximum depth of each tree. Controls complexity and potential overfitting.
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

        <div className="space-y-2">
          <Label htmlFor="criterion">Split Criterion</Label>
          <Select value={criterion} onValueChange={setCriterion}>
            <SelectTrigger id="criterion">
              <SelectValue placeholder="Select criterion" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="gini">Gini Impurity</SelectItem>
              <SelectItem value="entropy">Entropy</SelectItem>
            </SelectContent>
          </Select>
          <p className="text-xs text-muted-foreground">Function to measure the quality of a split.</p>
        </div>

        <div className="flex items-center space-x-2">
          <Switch id="bootstrap" checked={bootstrapSamples} onCheckedChange={setBootstrapSamples} />
          <Label htmlFor="bootstrap">Use bootstrap samples</Label>
        </div>

        <div className="rounded-md bg-muted p-4">
          <h4 className="mb-2 text-sm font-medium">About Random Forests</h4>
          <p className="text-sm text-muted-foreground">
            Random forests are an ensemble learning method that operates by constructing multiple decision trees during
            training. They correct for decision trees' habit of overfitting to their training set, resulting in improved
            generalization.
          </p>
        </div>
      </CardContent>
    </Card>
  )
}
