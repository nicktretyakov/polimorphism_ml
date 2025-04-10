"use client"

import { useState } from "react"
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Progress } from "@/components/ui/progress"
import { Slider } from "@/components/ui/slider"
import { Label } from "@/components/ui/label"
import { Switch } from "@/components/ui/switch"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { Play, Pause, RotateCcw, Save } from "lucide-react"

export function TrainingPanel() {
  const [isTraining, setIsTraining] = useState(false)
  const [progress, setProgress] = useState(0)
  const [testSplit, setTestSplit] = useState(0.2)
  const [useValidation, setUseValidation] = useState(true)
  const [validationSplit, setValidationSplit] = useState(0.1)
  const [shuffle, setShuffle] = useState(true)
  const [selectedTab, setSelectedTab] = useState("config")

  // Training metrics
  const [trainingLoss, setTrainingLoss] = useState<number[]>([])
  const [validationLoss, setValidationLoss] = useState<number[]>([])
  const [currentEpoch, setCurrentEpoch] = useState(0)
  const [timeRemaining, setTimeRemaining] = useState("00:00:00")
  const [modelAccuracy, setModelAccuracy] = useState(0)

  const handleStartTraining = () => {
    setIsTraining(true)
    setProgress(0)
    setCurrentEpoch(0)
    setTrainingLoss([])
    setValidationLoss([])
    setSelectedTab("progress")

    // Simulate training progress
    const totalEpochs = 100
    let epoch = 0

    const interval = setInterval(() => {
      epoch += 1
      const newProgress = Math.floor((epoch / totalEpochs) * 100)
      setProgress(newProgress)
      setCurrentEpoch(epoch)

      // Generate fake metrics
      setTrainingLoss((prev) => [...prev, 1 - 0.7 * (epoch / totalEpochs)])
      setValidationLoss((prev) => [...prev, 1.1 - 0.75 * (epoch / totalEpochs)])

      // Calculate remaining time
      const remainingEpochs = totalEpochs - epoch
      const secondsRemaining = remainingEpochs * 2
      const hours = Math.floor(secondsRemaining / 3600)
      const minutes = Math.floor((secondsRemaining % 3600) / 60)
      const seconds = secondsRemaining % 60
      setTimeRemaining(
        `${hours.toString().padStart(2, "0")}:${minutes.toString().padStart(2, "0")}:${seconds.toString().padStart(2, "0")}`,
      )

      // Update accuracy
      setModelAccuracy(Math.min(99, Math.floor(70 + (epoch / totalEpochs) * 25)))

      if (epoch >= totalEpochs) {
        clearInterval(interval)
        setIsTraining(false)
        setProgress(100)
      }
    }, 200)
  }

  const handleStopTraining = () => {
    setIsTraining(false)
  }

  const handleReset = () => {
    setIsTraining(false)
    setProgress(0)
    setCurrentEpoch(0)
    setTrainingLoss([])
    setValidationLoss([])
    setModelAccuracy(0)
  }

  return (
    <Card className="w-full">
      <CardHeader>
        <CardTitle>Model Training</CardTitle>
        <CardDescription>Configure training parameters and start the training process</CardDescription>
      </CardHeader>
      <CardContent>
        <Tabs value={selectedTab} onValueChange={setSelectedTab}>
          <TabsList className="grid w-full grid-cols-2">
            <TabsTrigger value="config">Configuration</TabsTrigger>
            <TabsTrigger value="progress">Training Progress</TabsTrigger>
          </TabsList>

          <TabsContent value="config" className="space-y-6 pt-4">
            <div className="space-y-4">
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <Label htmlFor="test-split">Test Split: {(testSplit * 100).toFixed(0)}%</Label>
                </div>
                <Slider
                  id="test-split"
                  min={0.1}
                  max={0.5}
                  step={0.01}
                  value={[testSplit]}
                  onValueChange={(value) => setTestSplit(value[0])}
                  disabled={isTraining}
                />
                <p className="text-xs text-muted-foreground">
                  Percentage of data to use for testing model performance.
                </p>
              </div>

              <div className="flex items-center space-x-2">
                <Switch
                  id="validation"
                  checked={useValidation}
                  onCheckedChange={setUseValidation}
                  disabled={isTraining}
                />
                <Label htmlFor="validation">Use validation split</Label>
              </div>

              {useValidation && (
                <div className="space-y-2 pl-6">
                  <div className="flex items-center justify-between">
                    <Label htmlFor="validation-split">Validation Split: {(validationSplit * 100).toFixed(0)}%</Label>
                  </div>
                  <Slider
                    id="validation-split"
                    min={0.05}
                    max={0.3}
                    step={0.01}
                    value={[validationSplit]}
                    onValueChange={(value) => setValidationSplit(value[0])}
                    disabled={isTraining}
                  />
                  <p className="text-xs text-muted-foreground">
                    Percentage of training data to use for validation during training.
                  </p>
                </div>
              )}

              <div className="flex items-center space-x-2">
                <Switch id="shuffle" checked={shuffle} onCheckedChange={setShuffle} disabled={isTraining} />
                <Label htmlFor="shuffle">Shuffle data before splitting</Label>
              </div>

              <div className="rounded-md bg-muted p-4">
                <h4 className="mb-2 text-sm font-medium">Training Information</h4>
                <p className="text-sm text-muted-foreground">
                  Training will use the configured model parameters and the selected dataset. The process may take
                  several minutes depending on the complexity of the model and the size of the dataset.
                </p>
              </div>
            </div>
          </TabsContent>

          <TabsContent value="progress" className="space-y-6 pt-4">
            <div className="space-y-4">
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <Label>Training Progress</Label>
                  <span className="text-sm font-medium">{progress}%</span>
                </div>
                <Progress value={progress} className="h-2" />
                <div className="flex justify-between text-xs text-muted-foreground">
                  <span>Epoch {currentEpoch}/100</span>
                  <span>Time remaining: {timeRemaining}</span>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-4">
                <div className="rounded-md border p-4">
                  <div className="text-sm font-medium text-muted-foreground">Training Loss</div>
                  <div className="text-2xl font-bold mt-1">
                    {trainingLoss.length > 0 ? trainingLoss[trainingLoss.length - 1].toFixed(4) : "N/A"}
                  </div>
                  <div className="h-20 mt-2 bg-muted/50 rounded-md flex items-end">
                    {trainingLoss.map((loss, i) => (
                      <div
                        key={i}
                        className="bg-primary w-1 mx-[1px]"
                        style={{ height: `${Math.max(5, 100 - loss * 100)}%` }}
                      />
                    ))}
                  </div>
                </div>

                <div className="rounded-md border p-4">
                  <div className="text-sm font-medium text-muted-foreground">Validation Loss</div>
                  <div className="text-2xl font-bold mt-1">
                    {validationLoss.length > 0 ? validationLoss[validationLoss.length - 1].toFixed(4) : "N/A"}
                  </div>
                  <div className="h-20 mt-2 bg-muted/50 rounded-md flex items-end">
                    {validationLoss.map((loss, i) => (
                      <div
                        key={i}
                        className="bg-destructive w-1 mx-[1px]"
                        style={{ height: `${Math.max(5, 100 - loss * 100)}%` }}
                      />
                    ))}
                  </div>
                </div>
              </div>

              <div className="rounded-md border p-4">
                <div className="text-sm font-medium text-muted-foreground">Current Accuracy</div>
                <div className="text-2xl font-bold mt-1">{modelAccuracy}%</div>
                <Progress value={modelAccuracy} className="h-2 mt-2" />
              </div>
            </div>
          </TabsContent>
        </Tabs>
      </CardContent>
      <CardFooter className="flex justify-between border-t p-4">
        <div>
          <Button variant="outline" onClick={handleReset} disabled={isTraining}>
            <RotateCcw className="mr-2 h-4 w-4" />
            Reset
          </Button>
        </div>
        <div className="flex space-x-2">
          {isTraining ? (
            <Button variant="destructive" onClick={handleStopTraining}>
              <Pause className="mr-2 h-4 w-4" />
              Stop
            </Button>
          ) : (
            <Button onClick={handleStartTraining}>
              <Play className="mr-2 h-4 w-4" />
              Start Training
            </Button>
          )}
          <Button variant="outline" disabled={progress < 100}>
            <Save className="mr-2 h-4 w-4" />
            Save Model
          </Button>
        </div>
      </CardFooter>
    </Card>
  )
}
